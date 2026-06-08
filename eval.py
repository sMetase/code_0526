import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import time
import torch
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings('ignore')
import re
from typing import List

from transformers import AutoTokenizer
from tqdm import tqdm
from torch.utils.data import DataLoader
from datasets import load_dataset
from util.llm_utils import get_encode_prompt, get_qa_prompt

from util.constant import *
from util.util import (
	evaluate_exact_match, evaluate_f1, evaluate_llm_as_a_judge,
	evaluate_match, save_jsonl, save_json
)

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate, get_class
from model.collator import eval_collator
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answers(outputs: List[str]) -> List[str]:

	pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

	results = []
	for output in outputs:
		match = pattern.search(output)
		if match:
			results.append(match.group(1).strip())
		else:
			results.append(output.strip())
	return results


def move_to_device(batch, device):
	"""
	Recursively move all torch.Tensors in a batch dict to the given device.
	"""
	if isinstance(batch, torch.Tensor):
		return batch.to(device)
	elif isinstance(batch, dict):
		return {k: move_to_device(v, device) for k, v in batch.items()}
	elif isinstance(batch, list):
		return [move_to_device(v, device) for v in batch]
	elif isinstance(batch, tuple):
		return tuple(move_to_device(v, device) for v in batch)
	else:
		return batch  # leave other types unchanged


@torch.no_grad()
def process_batch_on_gpu(
    model,
    data_batch,
    device,
    max_new_tokens=64,
):

    data_batch = {
        k: v.to(device)
        for k, v in data_batch.items()
    }

    outputs = model.generate(
        **data_batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    return extract_answers(outputs)


def load_eval_model(cfg, device):

    cfg.eval.model = Re2Model.from_pretained(cfg.model.checkpoint_dir)

    model = model.to(device)
    model.eval()

    return model


def run_inference(model, dataloader, device, cal_proxy):
	all_outputs, all_groundtruths, all_questions = [], [], []

	for data_batch, questions, gts in tqdm(dataloader):
		output = cal_proxy(model, data_batch.copy(), device)

		all_outputs.extend(output)
		all_groundtruths.extend(gts)
		all_questions.extend(questions)

	return all_outputs, all_groundtruths, all_questions


def compute_metrics(questions, outputs, groundtruths, cfg):
	metrics = {}

	metrics['exact_match'] = evaluate_exact_match(outputs, groundtruths)
	metrics['f1'] = evaluate_f1(outputs, groundtruths)
	metrics['match'] = evaluate_match(outputs, groundtruths)

	metrics['llm'] = evaluate_llm_as_a_judge(
		questions,
		outputs,
		groundtruths,
		model_name=judge_model_name,
		num_gpus=getattr(cfg.eval, 'num_gpus', 1),
	)

	return metrics


def evaluate(cfg, dir_path, device, save_path):

	print(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

	model = load_eval_model(cfg, device)

	dataset = load_dataset(dataset_dict[cfg.eval.dataset])['train']

	compressor = get_class(compressor_dict[cfg.eval.compressor])(
		target_compression=cfg.eval.cr,
	)

	datacollator = get_class(cfg.eval.data_collator)(
		model_name = cfg.eval.model,
		retrieval_top_k=cfg.model.retrieval_top_k
	)


	dataloader = DataLoader(
		dataset,
		batch_size=cfg.eval.batch_size,
		shuffle=False,
		collate_fn=datacollator,
		num_workers=0,
		pin_memory=True,
		drop_last=False
	)

	cal_proxy = process_batch_on_gpu

	outputs, gts, questions = run_inference(
		model, dataloader, device, cal_proxy
	)

	save_jsonl([
		{
			'question': questions[i],
			'output': outputs[i],
			'groundtruth': gts[i]
		}
		for i in range(len(outputs))
	], save_path)

	print(f"Saved intermediate results to {save_path}")

	del model
	torch.cuda.empty_cache()

	metrics = compute_metrics(questions, outputs, gts, cfg)

	return metrics


@hydra.main(version_base=None, config_path="conf", config_name="baseline")
def main(cfg):

	if cfg.train.device_id is None:
		device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
		if device.type == 'cuda':
			print(f"Detected {torch.cuda.device_count()} GPU(s), using device 0 by default")
		else:
			print("No GPU detected, using CPU")
	else:
		device = torch.device(f"cuda:{cfg.train.device_id}" if torch.cuda.is_available() else "cpu")

	log_dir = os.getenv("OCEANUS_WK_LOG_DIR")
	last_folder = os.path.basename(log_dir.rstrip("/"))
	
	dir_path = os.path.join(
		cfg.eval.evaluation_results_path,
		f"{cfg.eval.compressor}_{cfg.eval.dataset}_top{cfg.model.retrieval_top_k}"
	)
	os.makedirs(dir_path, exist_ok=True)
	print(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")
	config_path = os.path.join(dir_path, "config.yaml")
	OmegaConf.save(cfg, config_path)


	all_metrics = []
	for i in range(cfg.eval.repeat):
		print(f"\n=== Evaluation round {i+1}/{cfg.eval.repeat} ===")
		intermediate_path = os.path.join(
			dir_path,
			f"intermediate_results_{i+1}.jsonl"
		)
		metrics = evaluate(cfg, dir_path, device, intermediate_path)
		all_metrics.append(metrics)

	avg_metrics = {}
	for key in all_metrics[0].keys():
		if isinstance(all_metrics[0][key], (int, float)):
			avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
		else:
			avg_metrics[key] = all_metrics[-1][key]
	
	avg_metrics["history"] = all_metrics

	# --- Save final evaluation metrics ---
	final_eval_path = os.path.join(
		dir_path,
		f"{cfg.eval.dataset}_top{cfg.model.retrieval_top_k}_metrics_avg.json"
	)
	save_json(avg_metrics, final_eval_path)
	print(f"Saved averaged evaluation metrics to {final_eval_path}")


if __name__ == "__main__":
	main()