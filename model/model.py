import os
import torch
import torch.nn as nn
from peft import (
	LoraConfig,
	get_peft_model,
)
from transformers import (
	AutoTokenizer,
	AutoModelForCausalLM,
)

from util.constant import *
from .remapper import AMCAllocator


class Re2Model(nn.Module):

	def __init__(self, args):
		super().__init__()

		self.args = args

		self.topk = int(args.retrieval_top_k)
		self.doc_fusion = args.doc_fusion
		self.use_res = args.use_res
		self.max_slots = args.max_slots
		if self.use_res:
			self.max_slots = args.num_emb_tokens
		self.batch_size = int(args.batch_size)
		self.num_emb_tokens = args.num_emb_tokens
		self.num_doc_tokens = args.num_doc_tokens

		self.tokenizer = AutoTokenizer.from_pretrained(
			args.model_name,
			use_fast=True,
			trust_remote_code=True,
			padding_side="left"
		)

		special_tokens = [
			ENCODE_TOKEN,
			SOFT_PROMPT_START,
			SOFT_PROMPT_END,
			SOFT_PROMPT_TOKEN,
			RANK_TOKEN,
		]

		self.tokenizer.add_tokens(
			special_tokens,
			special_tokens=True
		)

		base_model = AutoModelForCausalLM.from_pretrained(
			args.model_name,
			torch_dtype=torch.bfloat16,
			attn_implementation=args.attn_impl,
			low_cpu_mem_usage=True,
		)

		base_model.resize_token_embeddings(len(self.tokenizer))


		encoder_lora_config = LoraConfig(
			r=16,
			lora_alpha=32,
			lora_dropout=0.1,
			target_modules='all-linear',
			bias="none",
			task_type="CAUSAL_LM",
		)

		self.model = get_peft_model(
			base_model,
			encoder_lora_config,
			adapter_name="encoder"
		)

		generator_lora_config = LoraConfig(
			r=16,
			lora_alpha=32,
			lora_dropout=0.1,
			target_modules='all-linear',
			bias="none",
			task_type="CAUSAL_LM",
		)

		self.model.add_adapter(
			"generator",
			generator_lora_config
		)

		self.encode_token_id = self.tokenizer.convert_tokens_to_ids(
			ENCODE_TOKEN
		)

		self.soft_prompt_token_id = self.tokenizer.convert_tokens_to_ids(
			SOFT_PROMPT_TOKEN
		)

		self.soft_prompt_start_id = self.tokenizer.convert_tokens_to_ids(
			SOFT_PROMPT_START
		)

		self.soft_prompt_end_id = self.tokenizer.convert_tokens_to_ids(
			SOFT_PROMPT_END
		)

		self.rerank_token_id = self.tokenizer.convert_tokens_to_ids(
			RANK_TOKEN
		)

		# =========================================================
		# 6. embedding layer
		# =========================================================

		self.embedding_layer = self.model.get_input_embeddings()

		hidden_size = self.model.config.hidden_size

		device = next(self.model.parameters()).device
		dtype = next(self.model.parameters()).dtype

		self.encode_token_embedding = nn.Embedding(
			1,
			hidden_size,
			device=device,
			dtype=dtype
		)

		self.soft_prompt_start_embedding = nn.Embedding(
			1,
			hidden_size,
			device=device,
			dtype=dtype
		)

		self.soft_prompt_end_embedding = nn.Embedding(
			1,
			hidden_size,
			device=device,
			dtype=dtype
		)

		self.rerank_token_embedding = nn.Embedding(
			1,
			hidden_size,
			device=device,
			dtype=dtype
		)

		with torch.no_grad():

			self.encode_token_embedding.weight.copy_(
				self.embedding_layer.weight[
					self.encode_token_id
				].unsqueeze(0)
			)

			self.soft_prompt_start_embedding.weight.copy_(
				self.embedding_layer.weight[
					self.soft_prompt_start_id
				].unsqueeze(0)
			)

			self.soft_prompt_end_embedding.weight.copy_(
				self.embedding_layer.weight[
					self.soft_prompt_end_id
				].unsqueeze(0)
			)

			self.rerank_token_embedding.weight.copy_(
				self.embedding_layer.weight[
					self.rerank_token_id
				].unsqueeze(0)
			)


		hidden_size = self.model.config.hidden_size
		dtype = next(self.model.parameters()).dtype

		self.remapper = AMCAllocator(
			embed_dim=hidden_size,
			max_slots=self.max_slots,
		).to(dtype=dtype)


		self.model.config.use_cache = False


		self.set_trainable()

		self.print_trainable_parameters()


	def set_trainable(self):

		for p in self.model.parameters():
			p.requires_grad = False

		for name, p in self.model.named_parameters():

			if "lora_" in name:
				p.requires_grad = True

		self.embedding_layer.weight.requires_grad = False

		for p in self.encode_token_embedding.parameters():
			p.requires_grad = True

		for p in self.soft_prompt_start_embedding.parameters():
			p.requires_grad = True

		for p in self.soft_prompt_end_embedding.parameters():
			p.requires_grad = True

		for p in self.rerank_token_embedding.parameters():
			p.requires_grad = True

		self.remapper.set_trainable()


	def print_trainable_parameters(self):

		trainable = 0
		total = 0

		for p in self.parameters():

			total += p.numel()

			if p.requires_grad:
				trainable += p.numel()

		print("=" * 80)
		print(f"Trainable params: {trainable / 1e6:.2f}M")
		print(f"Total params:      {total / 1e6:.2f}M")
		print(f"Trainable ratio:   {100 * trainable / total:.4f}%")
		print("=" * 80)


	def encode(
		self,
		encoder_input_ids,
		encoder_attention_mask,
	):

		self.model.set_adapter("encoder")

		device = self.model.device
		encoder_input_ids = encoder_input_ids.to(device)
		encoder_attention_mask = encoder_attention_mask.to(device)

		encoder_embeds = self.embedding_layer(encoder_input_ids)
		encoder_embeds[encoder_input_ids == self.encode_token_id] = \
			self.encode_token_embedding.weight[0]

		encoder_embeds[encoder_input_ids == self.soft_prompt_start_id] = \
			self.soft_prompt_start_embedding.weight[0]

		encoder_embeds[encoder_input_ids == self.soft_prompt_end_id] = \
			self.soft_prompt_end_embedding.weight[0]

		encoder_embeds[encoder_input_ids == self.rerank_token_id] = \
			self.rerank_token_embedding.weight[0]

		outputs = self.model(
			inputs_embeds=encoder_embeds,
			attention_mask=encoder_attention_mask,
			output_hidden_states=True,
			return_dict=True,
		)

		hidden = outputs.hidden_states[-1]

		B, S, D = hidden.shape

		flat_hidden = hidden.reshape(B * S, D)
		flat_ids = encoder_input_ids.reshape(B * S)

		selected = flat_hidden[
			flat_ids == self.encode_token_id
		]

		selected = selected.reshape(
			-1,
			self.num_emb_tokens * D
		)

		return selected

	def compress(
		self,
		encoder_input_ids,
		encoder_attention_mask,
		force_slots=None
	):
		embeddings = self.encode(
			encoder_input_ids,
			encoder_attention_mask
		)

		D = embeddings.shape[1] // self.num_emb_tokens

		embeddings = embeddings.view(
			-1,
			self.topk,
			self.num_emb_tokens,
			D
		)

		logits = self.model.lm_head(embeddings)

		B, K, M, D = embeddings.shape
		V = logits.shape[-1]

		if getattr(self, "doc_fusion", True):
			embeddings_remap = embeddings.reshape(B, K*M, D)
			logits_remap = logits.reshape(B, K*M, V)

			remap_output = self.remapper(
				logits=logits_remap,
				embedding_matrix=self.embedding_layer.weight,
				embeddings=embeddings_remap,
				special_ids=self.tokenizer.all_special_ids,
				force_slots=force_slots
			)

		else:
			embeddings_flat = embeddings.view(B*K, M, D)
			logits_flat = logits.view(B*K, M, V)
			remap_output = self.remapper(
				logits=logits_flat,
				embedding_matrix=self.embedding_layer.weight,
				embeddings=embeddings_flat,
				special_ids=self.tokenizer.all_special_ids,
				force_slots=force_slots
			)
			if "slots" in remap_output:
				remap_output["slots"] = remap_output["slots"].view(B, -1, D)
			if "slot_mask" in remap_output:
				remap_output["slot_mask"] = remap_output["slot_mask"].view(B, K*M)


		if self.use_res and "slots" in remap_output:
			remap_output["slots"] = remap_output["slots"] + embeddings

		return remap_output
	
	def get_remapped_embeddings(
		self,
		embeddings,
		temperature=1.0,
	):
		orig_dtype = embeddings.dtype
		device = embeddings.device

		self.model.set_adapter("encoder")
		
		lm_head_dtype = self.model.lm_head.weight.dtype
		embeddings_target = embeddings.to(dtype=lm_head_dtype)
		
		logits = self.model.lm_head(embeddings_target)
		logits = logits.float()
		logits = logits - logits.max(dim=-1, keepdim=True).values


		self.model.set_adapter("generator")
		embedding_matrix = self.model.get_input_embeddings().weight # [vocab_size, hidden_size]
		
		vocab_size = min(logits.shape[-1], embedding_matrix.shape[0])
		special_ids = getattr(self, "tokenizer", None).all_special_ids if hasattr(self, "tokenizer") else None
		
		if special_ids is not None:
			mask = torch.ones(vocab_size, dtype=torch.bool, device=device)
			for sid in special_ids:
				if sid < vocab_size:
					mask[sid] = False
			
			logits.masked_fill_(~mask.unsqueeze(0).unsqueeze(0), float('-inf'))


		probs = torch.softmax(logits / temperature, dim=-1)

		probs = probs[..., :vocab_size]
		embedding_matrix_target = embedding_matrix[:vocab_size].to(dtype=torch.float32, device=device)

		soft_embeddings = torch.matmul(probs, embedding_matrix_target)
		
		return soft_embeddings.to(dtype=orig_dtype)


	def prepare_generator_input(
		self,
		slots,
		slot_mask,
		generator_input_ids,
		generator_attention_mask,
		generator_labels=None
	):
		device = self.model.device
		dtype = slots.dtype

		generator_input_ids = generator_input_ids.to(device)
		generator_attention_mask = generator_attention_mask.to(device)

		if generator_labels is not None:
			generator_labels = generator_labels.to(device)

		input_embeds = self.embedding_layer(generator_input_ids)

		input_embeds[generator_input_ids == self.soft_prompt_start_id] = \
			self.soft_prompt_start_embedding.weight[0]

		input_embeds[generator_input_ids == self.soft_prompt_end_id] = \
			self.soft_prompt_end_embedding.weight[0]

		input_embeds[generator_input_ids == self.rerank_token_id] = \
			self.rerank_token_embedding.weight[0]

		input_embeds[generator_input_ids == self.encode_token_id] = \
			self.encode_token_embedding.weight[0]

		B, S, D = input_embeds.shape

		new_embeds = []
		new_masks = []

		use_labels = generator_labels is not None
		if use_labels:
			new_labels = []

		for i in range(B):
			soft_pos = (
				generator_input_ids[i]
				== self.soft_prompt_token_id
			).nonzero(as_tuple=True)[0]

			if len(soft_pos) == 0:
				new_embeds.append(input_embeds[i])
				new_masks.append(generator_attention_mask[i])
				if use_labels:
					new_labels.append(generator_labels[i])
				continue

			start = soft_pos[0]
			end = soft_pos[-1]

			prefix_embeds = input_embeds[i, :start]
			suffix_embeds = input_embeds[i, end + 1:]

			prefix_mask = generator_attention_mask[i, :start]
			suffix_mask = generator_attention_mask[i, end + 1:]

			valid_len = int(slot_mask[i].sum())
			current_slots = slots[i, :valid_len]
			current_slot_mask = slot_mask[i, :valid_len]

			soft_len_scalar = slot_mask[i].sum()
			
			gradient_bridge = 1.0 + (soft_len_scalar - soft_len_scalar.detach())

			current_slots = current_slots * gradient_bridge.view(1, 1)
			current_slot_mask = current_slot_mask * gradient_bridge

			combined_embeds = torch.cat(
				[
					prefix_embeds,
					current_slots,
					suffix_embeds
				],
				dim=0
			)

			combined_mask = torch.cat(
				[
					prefix_mask,
					current_slot_mask,
					suffix_mask
				],
				dim=0
			)

			new_embeds.append(combined_embeds)
			new_masks.append(combined_mask)

			if use_labels:
				prefix_labels = generator_labels[i, :start]
				suffix_labels = generator_labels[i, end + 1:]

				slot_labels = torch.full(
					(valid_len,),
					IGNORE_TOKEN_ID,
					device=device,
					dtype=generator_labels.dtype
				)

				combined_labels = torch.cat(
					[
						prefix_labels,
						slot_labels,
						suffix_labels
					],
					dim=0
				)
				new_labels.append(combined_labels)

		from torch.nn.utils.rnn import pad_sequence

		final_embeds = pad_sequence(
			new_embeds,
			batch_first=True
		).to(dtype=dtype, device=device)

		final_masks = pad_sequence(
			new_masks,
			batch_first=True,
			padding_value=0
		).to(device)

		if use_labels:
			final_labels = pad_sequence(
				new_labels,
				batch_first=True,
				padding_value=IGNORE_TOKEN_ID
			).to(device)

			return (
				final_embeds,
				final_masks,
				final_labels
			)

		return final_embeds, final_masks


	def forward(
		self,
		encoder_input_ids,
		encoder_attention_mask,
		generator_input_ids,
		generator_attention_mask,
		generator_labels,
		force_slots=None
	):
		if self.use_res:
			force_slots=self.max_slots

		encoder_out = self.compress(
			encoder_input_ids,
			encoder_attention_mask,
			force_slots=force_slots
		)

		soft_embeddings = encoder_out["slots"]
		embeddings_mask = encoder_out["slot_mask"]
		remapper_loss = encoder_out["loss"]

		self.model.set_adapter("generator")

		(
			input_embeds,
			input_masks,
			final_labels
		) = self.prepare_generator_input(
			soft_embeddings,
			embeddings_mask,
			generator_input_ids,
			generator_attention_mask,
			generator_labels
		)

		outputs = self.model(
			inputs_embeds=input_embeds,
			attention_mask=input_masks,
			labels=final_labels,
			return_dict=True,
		)

		total_loss = outputs.loss + remapper_loss

		return {
			"loss": total_loss,
			"gen_loss": outputs.loss.detach(),
			"remapper_loss": remapper_loss.detach(),
			"avg_slots": encoder_out.get("avg_slots", 0.0),
			"total_slots": float(
				encoder_out.get("total_slots", 0.0)
			)
		}


	@torch.no_grad()
	def generate(
		self,
		encoder_input_ids,
		encoder_attention_mask,
		generator_input_ids,
		generator_attention_mask,
		force_slots=None,
		max_new_tokens=256,
		temperature=0.7,
	):
		if self.use_res:
			force_slots=self.max_slots

		encoder_out = self.compress(
			encoder_input_ids,
			encoder_attention_mask,
			force_slots=force_slots
		)

		soft_embeddings = encoder_out["slots"]
		embeddings_mask = encoder_out["slot_mask"]

		self.model.set_adapter("generator")

		input_embeds, input_masks = self.prepare_generator_input(
			soft_embeddings,
			embeddings_mask,
			generator_input_ids,
			generator_attention_mask,
			generator_labels=None
		)

		outputs = self.model.generate(
			input_ids=None,
			inputs_embeds=input_embeds,
			attention_mask=input_masks,
			max_new_tokens=1024,
			temperature=0.2,
			use_cache=True
		)

		texts = self.tokenizer.batch_decode(
		outputs,
		skip_special_tokens=True
	)

		return texts

	def save(self, output_dir):

		os.makedirs(output_dir, exist_ok=True)


		self.model.save_pretrained(
			os.path.join(output_dir, "encoder_adapter"),
			selected_adapters=["encoder"]
		)

		self.model.save_pretrained(
			os.path.join(output_dir, "generator_adapter"),
			selected_adapters=["generator"]
		)

		self.tokenizer.save_pretrained(
			os.path.join(output_dir, "tokenizer")
		)

		special_embeddings = {
			"encode_token": self.encode_token_embedding.weight.detach().cpu(),
			"soft_prompt_start": self.soft_prompt_start_embedding.weight.detach().cpu(),
			"soft_prompt_end": self.soft_prompt_end_embedding.weight.detach().cpu(),
			"rerank_token": self.rerank_token_embedding.weight.detach().cpu(),
		}

		torch.save(
			special_embeddings,
			os.path.join(output_dir, "special_embeddings.pt")
		)

		self.remapper.save(output_dir)

		print(f"Saved checkpoint to {output_dir}")


	@classmethod
	def from_pretrained(cls, args, ckpt_dir, is_trainable=False):

		import os
		import torch

		model = cls(args)

		encoder_adapter_path = os.path.join(
			ckpt_dir,
			"encoder_adapter",
			"encoder"
		)

		encoder_config_path = os.path.join(
			encoder_adapter_path,
			"adapter_config.json"
		)

		if not os.path.exists(encoder_config_path):
			raise ValueError(
				f"Missing encoder adapter: {encoder_config_path}"
			)

		model.model.load_adapter(
			encoder_adapter_path,
			adapter_name="encoder",
			is_trainable=is_trainable
		)

		generator_adapter_path = os.path.join(
			ckpt_dir,
			"generator_adapter",
			"generator"
		)

		generator_config_path = os.path.join(
			generator_adapter_path,
			"adapter_config.json"
		)

		if not os.path.exists(generator_config_path):
			raise ValueError(
				f"Missing generator adapter: {generator_config_path}"
			)

		model.model.load_adapter(
			generator_adapter_path,
			adapter_name="generator",
			is_trainable=is_trainable
		)


		model.model.set_adapter("generator")

		print("Loaded LoRA adapters")
		special_embedding_path = os.path.join(
			ckpt_dir,
			"special_embeddings.pt"
		)

		special_embeddings = torch.load(
			special_embedding_path,
			map_location="cpu"
		)

		with torch.no_grad():

			model.encode_token_embedding.weight.copy_(
				special_embeddings["encode_token"]
			)

			model.soft_prompt_start_embedding.weight.copy_(
				special_embeddings["soft_prompt_start"]
			)

			model.soft_prompt_end_embedding.weight.copy_(
				special_embeddings["soft_prompt_end"]
			)

			model.rerank_token_embedding.weight.copy_(
				special_embeddings["rerank_token"]
			)

		print("Loaded special embeddings")
		remapper_path = os.path.join(
			ckpt_dir,
			"allocator.pt"
		)

		model.remapper.load(remapper_path)

		print("Loaded remapper")

		return model