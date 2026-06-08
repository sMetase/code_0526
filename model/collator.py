from abc import ABC

import torch
from transformers import AutoTokenizer

from util.constant import *
from .util import PromptBuilder


class DataCollator(ABC):

    def __init__(self, args):

        self.args = args

        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model.model_name,
            padding_side="left",
            use_fast=True,
            trust_remote_code=True
        )

        self.special_tokens = [
            ENCODE_TOKEN,
            SOFT_PROMPT_START,
            SOFT_PROMPT_TOKEN,
            SOFT_PROMPT_END,
            RANK_TOKEN,
        ]

        self.tokenizer.add_tokens(
            self.special_tokens,
            special_tokens=True
        )

        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.encode_token_id = self.tokenizer.convert_tokens_to_ids(
            ENCODE_TOKEN
        )

        self.soft_prompt_token_id = self.tokenizer.convert_tokens_to_ids(
            SOFT_PROMPT_TOKEN
        )


        self.prompt_builder = PromptBuilder(
            self.tokenizer
        )

    def build_labels(
        self,
        input_ids,
        attention_mask,
    ):

        labels = input_ids.clone()

        # left padding
        labels[attention_mask == 0] = IGNORE_TOKEN_ID

        return labels


    def mask_non_assistant_tokens(
        self,
        input_ids,
        labels,
    ):

        tokenizer = self.tokenizer

        for i in range(input_ids.shape[0]):

            ids = input_ids[i]

            text = tokenizer.decode(
                ids,
                skip_special_tokens=False
            )


            assistant_start = None

            if "<|im_start|>assistant" in text:

                pos = text.rfind("<|im_start|>assistant")

                prefix = text[:pos]

                assistant_start = len(
                    tokenizer(
                        prefix,
                        add_special_tokens=False
                    )["input_ids"]
                )

            elif "[/INST]" in text:

                pos = text.rfind("[/INST]")

                prefix = text[:pos + len("[/INST]")]

                assistant_start = len(
                    tokenizer(
                        prefix,
                        add_special_tokens=False
                    )["input_ids"]
                )

            else:

                raise ValueError(
                    "Cannot locate assistant response."
                )

            labels[i, :assistant_start] = IGNORE_TOKEN_ID

        return labels


class TrainCollator(DataCollator):

    def __call__(self, batch):

        questions = [
            item["question"]
            for item in batch
        ]

        documents = [
            item["retrieved_docs"][
                :self.args.model.retrieval_top_k
            ]
            for item in batch
        ]

        answers = [
            item["golden_answers"][0]
            for item in batch
        ]

        # =====================================================
        # encode prompts
        # =====================================================

        encode_prompts = (
            self.prompt_builder.build_encode_prompts(
                questions=questions,
                documents=documents,
                num_emb_tokens=self.args.model.num_emb_tokens
            )
        )

        encoder_inputs = self.tokenizer(
            encode_prompts,
            padding=True,
            truncation=True,
            max_length=self.args.model.encoder_max_length,
            return_tensors="pt"
        )

        # =====================================================
        # generator prompts
        # =====================================================

        qa_prompts = (
            self.prompt_builder.build_qa_prompts(
                questions=questions,
                answers=answers,
                num_soft_prompt_tokens=self.args.model.num_doc_tokens,
                train=True
            )
        )

        generator_inputs = self.tokenizer(
            qa_prompts,
            padding=True,
            truncation=True,
            max_length=self.args.model.generator_max_length,
            return_tensors="pt"
        )

        generator_input_ids = generator_inputs["input_ids"]

        generator_attention_mask = (
            generator_inputs["attention_mask"]
        )

        generator_labels = self.build_labels(
            generator_input_ids,
            generator_attention_mask
        )

        generator_labels = self.mask_non_assistant_tokens(
            generator_input_ids,
            generator_labels
        )

        return {


            "encoder_input_ids":
                encoder_inputs["input_ids"],

            "encoder_attention_mask":
                encoder_inputs["attention_mask"],

            # =================================================
            # generator
            # =================================================

            "generator_input_ids":
                generator_input_ids,

            "generator_attention_mask":
                generator_attention_mask,

            "generator_labels":
                generator_labels,
        }


class TestCollator(DataCollator):

    def __call__(self, batch):

        questions = [
            item["question"]
            for item in batch
        ]

        documents = [
            item["retrieved_docs"][
                :self.args.model.retrieval_top_k
            ]
            for item in batch
        ]

        answers = [
            item.get("golden_answers", [""])
            for item in batch
        ]

        # =====================================================
        # encode prompts
        # =====================================================

        encode_prompts = (
            self.prompt_builder.build_encode_prompts(
                questions=questions,
                documents=documents,
                num_emb_tokens=self.args.model.num_emb_tokens
            )
        )

        encoder_inputs = self.tokenizer(
            encode_prompts,
            padding=True,
            truncation=True,
            max_length=self.args.model.encoder_max_length,
            return_tensors="pt"
        )

        qa_prompts = (
            self.prompt_builder.build_qa_prompts(
                questions=questions,
                answers=answers,
                num_soft_prompt_tokens=self.args.model.num_doc_tokens,
                train=False
            )
        )

        generator_inputs = self.tokenizer(
            qa_prompts,
            padding=True,
            truncation=True,
            max_length=self.args.model.generator_max_length,
            return_tensors="pt"
        )

        return {

            "encoder_input_ids":
                encoder_inputs["input_ids"],

            "encoder_attention_mask":
                encoder_inputs["attention_mask"],

            "generator_input_ids":
                generator_inputs["input_ids"],

            "generator_attention_mask":
                generator_inputs["attention_mask"]
        }, questions, answers