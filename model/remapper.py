import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


class AMCAllocator(nn.Module):
	def __init__(
		self,
		embed_dim: int = 4096,
		max_slots: int = 8,
		hidden_dim: int = 256,
		rate_lambda: float = 0.1,
		top_k: int = 2048,
		use_gate: bool = False,
	):
		super().__init__()
		self.max_slots = max_slots
		self.embed_dim = embed_dim
		self.rate_lambda = rate_lambda
		self.top_k = top_k
		self.use_gate = use_gate
		self.embed_feat_dim = 128

		self.kv_proj = nn.Linear(embed_dim, self.embed_feat_dim * 2)
		self.q_proj = nn.Linear(embed_dim, self.embed_feat_dim)
		self.target_proxy = nn.Parameter(torch.randn(1, 1, self.embed_feat_dim))


		cqi_dim = 5
		self.policy_input_dim = cqi_dim + self.embed_feat_dim
		
		self.policy_net = nn.Sequential(
			nn.Linear(self.policy_input_dim, hidden_dim),
			nn.ReLU(),
			nn.Linear(hidden_dim, max_slots)
		)

		self.slot_bias = nn.Parameter(torch.zeros(max_slots))
		self.norm = nn.LayerNorm(embed_dim)

	def set_trainable(self, is_trainable: bool = True):
		model_core = self.module if hasattr(self, "module") else self

		for name, param in model_core.named_parameters():
			param.requires_grad = is_trainable
			

	def extract_block_cqi_stats(self, probs: torch.Tensor):
		eps = 1e-12
		entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1)
		max_p = torch.max(probs, dim=-1)[0]
		top10_cum = torch.sum(torch.topk(probs, 10, dim=-1).values, dim=-1)
		variance = torch.var(probs, dim=-1)
		effective_support = (probs > 0.01).float().sum(dim=-1) / probs.shape[-1]

		stats = torch.stack([entropy, max_p, top10_cum, variance, effective_support], dim=-1)
		return stats.mean(dim=1) 

	def attention_proxy_pooling(self, embeddings: torch.Tensor, external_query: torch.Tensor = None):
		bs, m, d = embeddings.shape
		kv_states = self.kv_proj(embeddings)
		k, v = torch.chunk(kv_states, chunks=2, dim=-1)
		
		if external_query is not None:
			q = self.q_proj(external_query)
		else:
			q = self.target_proxy.expand(bs, -1, -1)

		pooled_feat = F.scaled_dot_product_attention(query=q, key=k, value=v)
		return pooled_feat.squeeze(1)

	def global_residual_pooling(self, top_p, top_embeds, target_slots):
		bs, num_mem, k, d = top_embeds.shape
		flat_p = top_p.view(bs, num_mem * k)
		flat_embeds = top_embeds.view(bs, num_mem * k, d)

		all_slots = []
		all_energies = []

		s0_norm_p = flat_p / (flat_p.sum(dim=-1, keepdim=True) + 1e-12)
		s0 = torch.einsum('bk,bkd->bd', s0_norm_p, flat_embeds)
		all_slots.append(s0)
		all_energies.append(flat_p.sum(dim=-1, keepdim=True))

		if target_slots > 1:
			curr_accumulated = s0
			for i in range(1, target_slots):
				sim = F.cosine_similarity(curr_accumulated.unsqueeze(1), flat_embeds, dim=-1)
				res_w = flat_p * (1.0 - sim)
				energy_i = res_w.sum(dim=-1, keepdim=True)
				all_energies.append(energy_i)
				
				si = torch.einsum('bk,bkd->bd', res_w, flat_embeds)
				all_slots.append(si)
				curr_accumulated = curr_accumulated + si

		return torch.stack(all_slots, dim=1), torch.stack(all_energies, dim=1)

	def forward(
		self,
		logits: torch.Tensor,
		embedding_matrix: torch.Tensor,
		embeddings: torch.Tensor,
		external_query: torch.Tensor = None,
		special_ids: list = None,
		force_slots: int = None
	):
		bs, num_mem, vocab = logits.shape
		device = logits.device
		dtype = logits.dtype

		if special_ids is not None:
			mask = torch.ones(vocab, device=device, dtype=dtype)
			mask[special_ids] = 0.0
			logits = logits + (1.0 - mask) * torch.finfo(dtype).min
		probs = torch.softmax(logits, dim=-1)

		block_cqi = self.extract_block_cqi_stats(probs).to(dtype)
		block_embed = self.attention_proxy_pooling(embeddings, external_query)
		fused_block_feat = torch.cat([block_cqi, block_embed], dim=-1)

		slot_logits = self.policy_net(fused_block_feat) + self.slot_bias
		soft_probs = torch.softmax(slot_logits, dim=-1)
	
		slot_values = torch.arange(1, self.max_slots + 1, device=device, dtype=dtype)
		soft_counts = torch.sum(soft_probs * slot_values, dim=-1)
		hard_counts = (torch.argmax(slot_logits, dim=-1) + 1).to(dtype)

		if force_slots is not None:
			slot_counts = torch.full_like(hard_counts, float(force_slots))
			actual_counts = slot_counts
		else:
			slot_counts = hard_counts + (soft_counts - soft_counts.detach())
			actual_counts = hard_counts

		slot_indices = torch.arange(1, self.max_slots + 1, device=device, dtype=dtype).view(1, -1).expand(bs, -1)
		hard_mask = (slot_indices <= actual_counts.unsqueeze(1)).to(dtype)
		soft_mask = torch.sigmoid((slot_counts.unsqueeze(1) - slot_indices) / 0.1)
		ste_mask = hard_mask + (soft_mask - soft_mask.detach())
		top_p, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
		top_embeds = embedding_matrix[top_idx]

		raw_slots, layer_energies = self.global_residual_pooling(top_p, top_embeds, self.max_slots)
		padded_slots = self.norm(raw_slots)

		current_avg_slots = slot_counts.mean()
		
		min_expected_slots = 2.0
		max_expected_slots = 6.5
		
		lower_bound_penalty = F.relu(min_expected_slots - current_avg_slots) ** 2
		upper_bound_penalty = F.relu(current_avg_slots - max_expected_slots) ** 2
		boundary_loss_weight = 2.0
		boundary_loss = (lower_bound_penalty + upper_bound_penalty) * boundary_loss_weight

		eps = 1e-8

		slot_usage = ste_mask.float().mean(dim=0)

		entropy = -(
			slot_usage * torch.log(slot_usage + eps)
			+ (1 - slot_usage) * torch.log(1 - slot_usage + eps)
		)

		diversity_loss_weight = 0.05
		diversity_loss = -entropy.mean() * diversity_loss_weight

		boundary_loss += diversity_loss
		with torch.no_grad():
			hard_lengths = ste_mask.sum(dim=-1) 
			current_avg_slots_tb = hard_lengths.mean().item()
			current_total_slots_tb = hard_lengths.sum().item()

		return {
			"slots": padded_slots,         
			"slot_mask": ste_mask,         
			"slot_counts": slot_counts,    
			"loss": boundary_loss,
			"layer_energies": layer_energies,
			"avg_slots": float(current_avg_slots_tb),      
			"total_slots": float(current_total_slots_tb),  
		} 


	def save(self, save_dir: str, filename: str = "allocator.pt"):
		is_distributed = torch.distributed.is_initialized()
		rank = torch.distributed.get_rank() if is_distributed else 0
		if rank == 0:
			os.makedirs(save_dir, exist_ok=True)
			full_path = os.path.join(save_dir, filename)
			model_to_save = self.module if hasattr(self, "module") else self
			state_dict = model_to_save.state_dict()
			config_and_weights = {
				"state_dict": state_dict,
				"hyperparameters": {
					"embed_dim": self.embed_dim,
					"max_slots": self.max_slots,
					"embed_feat_dim": self.embed_feat_dim,
					"top_k": self.top_k
				}
			}
			torch.save(config_and_weights, full_path)
			
		if is_distributed:
			torch.distributed.barrier()

	def load(self, load_path: str, map_location: str = "cpu"):
			
		checkpoint = torch.load(load_path, map_location=map_location)


		state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
		
		model_to_load = self.module if hasattr(self, "module") else self
		
		missing_keys, unexpected_keys = model_to_load.load_state_dict(state_dict, strict=True)