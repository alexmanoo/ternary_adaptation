import torch
from torch.utils.data import Dataset
from datasets import load_dataset
import transformers
from dataclasses import dataclass


def _tokenize_text(tokenizer, text, max_seq_len=None):
    kwargs = {"padding": False}
    if max_seq_len is not None:
        kwargs["truncation"] = True
        kwargs["max_length"] = max_seq_len
    else:
        kwargs["truncation"] = False
    return tokenizer(text, **kwargs)


def _encode_with_chat_template(tokenizer, messages, max_seq_len=None):
    prompt_messages = messages[:-1]

    full_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=False,
    )

    if tokenizer.eos_token and not full_text.endswith(tokenizer.eos_token):
        full_text = full_text + tokenizer.eos_token

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    tokenized_full = _tokenize_text(tokenizer, full_text, max_seq_len=max_seq_len)
    tokenized_prompt = _tokenize_text(tokenizer, prompt_text, max_seq_len=max_seq_len)

    input_ids = tokenized_full["input_ids"]
    attention_mask = tokenized_full.get("attention_mask", [1] * len(input_ids))

    labels = input_ids.copy()
    prompt_len = min(len(tokenized_prompt["input_ids"]), len(labels))
    labels[:prompt_len] = [-100] * prompt_len

    return input_ids, attention_mask, labels


def _maybe_append_eos_id(tokenizer, input_ids):
    if tokenizer.eos_token_id is None:
        return input_ids
    if not input_ids or input_ids[-1] != tokenizer.eos_token_id:
        return input_ids + [tokenizer.eos_token_id]
    return input_ids


def _encode_with_chat_template_all_assistant_turns(tokenizer, messages, max_seq_len=None):
    """
    Encode a multi-turn chat and compute labels such that *all assistant turns*
    contribute to the loss, while all other tokens are masked with -100.

    This relies on the tokenizer's chat template to get consistent token
    boundaries between turns.
    """
    if not bool(getattr(tokenizer, "apply_chat_template", None)):
        raise ValueError("Tokenizer does not support apply_chat_template; cannot encode chat conversations reliably.")

    # Tokenize full conversation (token ids only, no padding here).
    full_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
    )
    # Ensure an EOS at the end (to match the single-turn helper behavior).
    full_ids = _maybe_append_eos_id(tokenizer, list(full_ids))

    if max_seq_len is not None and max_seq_len > 0:
        full_ids = full_ids[:max_seq_len]

    attention_mask = [1] * len(full_ids)
    labels = [-100] * len(full_ids)

    # For each assistant turn, unmask the assistant's token span by comparing
    # the token lengths of the chat template prefix vs. prefix+assistant.
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue

        # Prefix up to this assistant message, with generation prompt.
        prompt_ids_i = tokenizer.apply_chat_template(
            messages[:i],
            add_generation_prompt=True,
            tokenize=True,
        )
        start = len(prompt_ids_i)

        # Prefix including this assistant message (assistant content included).
        full_ids_i = tokenizer.apply_chat_template(
            messages[: i + 1],
            add_generation_prompt=False,
            tokenize=True,
        )
        # If this is the last message in the overall conversation, include EOS
        # consistently (so the EOS can be learned).
        if i == len(messages) - 1:
            full_ids_i = _maybe_append_eos_id(tokenizer, list(full_ids_i))
        end = len(full_ids_i)

        if max_seq_len is not None and max_seq_len > 0:
            start = min(start, max_seq_len)
            end = min(end, max_seq_len)

        if start < end and start < len(labels):
            end = min(end, len(labels))
            labels[start:end] = full_ids[start:end]

    return full_ids, attention_mask, labels

class AlpacaChatDataset(Dataset):
    def __init__(self, 
                 tokenizer: transformers.PreTrainedTokenizer, 
                 split="train", 
                 max_seq_len=-1, 
                 num_samples=-1, 
                 local_path=None):
        # dataset_hf_path = "tatsu-lab/alpaca"
        dataset_hf_path = "yahma/alpaca-cleaned"
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len if max_seq_len > 0 else None

        # TODO: If local_path is provided, load the dataset from the local path
        # otherwise, load from HF and save it in the path
        # if local_path:

        # Load the dataset
        # dataset = load_dataset(dataset_hf_path, split=split)
        # if num_samples > 0:
        #     dataset = dataset.select(range(num_samples))

        assert split in ["train", "validation"], f"Invalid split: {split}. Choose from ['train', 'validation']."
        full_dataset = load_dataset(dataset_hf_path, split="train")
        # full_dataset.cleanup_cache_files()
        splits = full_dataset.train_test_split(test_size=0.2, seed=42)
        dataset = splits["train"] if split == "train" else splits["test"]
        
        # Process dataset with custom template
        self.dataset = dataset.map(self.preprocess, batched=True)
        self.dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    def generate_prompt(self, instruction, input_text):
        if input_text and input_text.strip():
            template = (
                "Below is an instruction that describes a task, paired with an input that provides further context. "
                "Write a response that appropriately completes the request.\n\n"
                "### Instruction:\n{instruction}\n\n"
                "### Input:\n{input}\n\n"
                "### Response:\n"
            )
        else:
            template = (
                "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
                "### Instruction:\n{instruction}\n\n"
                "### Response:\n"
            )
        return template.format(instruction=instruction, input=input_text)

    def preprocess(self, examples):
        all_input_ids, all_attention_masks, all_labels = [], [], []

        for instruction, input_text, output in zip(examples["instruction"], examples["input"], examples["output"]):
            prompt = self.generate_prompt(instruction, input_text)

            full_text = prompt + output.strip() + self.tokenizer.eos_token

            # Tokenize the full text (no padding is done here; done dynamically later).
            tokenized_full = self.tokenizer(
                full_text,
                truncation=True,
                max_length=self.max_seq_len,
                padding=False
            )

            # Tokenize the prompt separately to get its length.
            tokenized_prompt = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_seq_len,
                padding=False
            )

            input_ids = tokenized_full["input_ids"]
            attention_mask = tokenized_full.get("attention_mask", [1] * len(input_ids))
            
            labels = input_ids.copy()
            prompt_len = len(tokenized_prompt["input_ids"])
            labels[:prompt_len] = [-100] * prompt_len

            # Check and warn if the tokenized input exceeds the max length
            if self.max_seq_len > 0 and len(input_ids) > self.max_seq_len:
                print(f"Warning: Input length {len(input_ids)} exceeds max length {self.max_seq_len}. Truncating.")
                input_ids = input_ids[:self.max_seq_len]
                attention_mask = attention_mask[:self.max_seq_len]
                labels = labels[:self.max_seq_len]

            all_input_ids.append(input_ids)
            all_attention_masks.append(attention_mask)
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


class DaringAnteaterDataset(Dataset):
    """
    Supervised fine-tuning dataset for `nvidia/Daring-Anteater`.

    NVIDIA-style preprocessing: concatenate raw turn values and supervise only
    Assistant tokens (all other tokens masked with -100). No role headers are
    added and the top-level `system` string is ignored.
    """

    def __init__(
        self,
        tokenizer: transformers.PreTrainedTokenizer,
        split: str = "train",
        max_seq_len: int = -1,
        num_samples: int = -1,
        dataset_hf_path: str = "nvidia/Daring-Anteater",
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len if max_seq_len > 0 else None
        self.dataset_hf_path = dataset_hf_path
        self.use_chat_template = bool(getattr(self.tokenizer, "apply_chat_template", None))

        assert split in ["train", "validation"], f"Invalid split: {split}. Choose from ['train', 'validation']."

        full_dataset = load_dataset(self.dataset_hf_path, split="train")

        # Keep only examples that have at least one assistant turn.
        full_dataset = full_dataset.filter(
            lambda ex: any(
                (t or {}).get("from") == "Assistant" or (t or {}).get("role") == "assistant"
                for t in (ex.get("conversations") or [])
            )
        )

        if num_samples and num_samples > 0:
            num_samples = min(num_samples, len(full_dataset))
            full_dataset = full_dataset.select(range(num_samples))

        splits = full_dataset.train_test_split(test_size=0.2, seed=42)
        dataset = splits["train"] if split == "train" else splits["test"]

        self.dataset = dataset.map(self.preprocess, batched=True)
        self.dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    @staticmethod
    def _turn_to_role(turn_from: str) -> str:
        if not turn_from:
            return "user"
        f = str(turn_from).strip().lower()
        if f == "user":
            return "user"
        if f == "assistant":
            return "assistant"
        if f == "system":
            return "system"
        return "user"

    def _build_messages(self, system_text, conversations):
        messages = []

        if system_text and isinstance(system_text, str) and system_text.strip():
            messages.append({"role": "system", "content": system_text.strip()})

        for turn in conversations or []:
            if not isinstance(turn, dict):
                continue
            role = self._turn_to_role(turn.get("from"))
            content = turn.get("value", "")
            if content is None:
                content = ""
            content = str(content)
            messages.append({"role": role, "content": content})

        return messages

    def preprocess(self, examples):
        all_input_ids, all_attention_masks, all_labels = [], [], []

        convos = examples["conversations"]

        for turns in convos:
            # Match NVIDIA reference: build a single sequence by concatenating
            # each turn's raw value plus a newline, supervise only assistant turns.
            input_ids = [self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id else []
            labels = [-100] if self.tokenizer.bos_token_id else []

            for turn in turns or []:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("from", "")
                value = turn.get("value", "")
                if value is None:
                    value = ""
                # NVIDIA uses value + "\n"
                turn_ids = self.tokenizer.encode(str(value) + "\n", add_special_tokens=False)
                if role == "Assistant":
                    turn_labels = turn_ids
                else:
                    turn_labels = [-100] * len(turn_ids)

                input_ids.extend(turn_ids)
                labels.extend(turn_labels)

                if self.max_seq_len is not None and len(input_ids) > self.max_seq_len:
                    break

            # Append EOS (label stays -100), matching NVIDIA.
            if self.tokenizer.eos_token_id is not None:
                input_ids.append(self.tokenizer.eos_token_id)
                labels.append(-100)

            attention_mask = [1] * len(input_ids)

            # Final truncate to max_seq_len (keep variable-length; no padding here).
            if self.max_seq_len is not None and len(input_ids) > self.max_seq_len:
                input_ids = input_ids[: self.max_seq_len]
                attention_mask = attention_mask[: self.max_seq_len]
                labels = labels[: self.max_seq_len]

            all_input_ids.append(input_ids)
            all_attention_masks.append(attention_mask)
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


class GSM8KDataset(Dataset):
    def __init__(self,
                 tokenizer: transformers.PreTrainedTokenizer,
                 split: str = "train",
                 max_seq_len: int = -1,
                 num_samples: int = -1,
                 config_name: str = "main"):
        dataset_hf_path = "openai/gsm8k"
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len if max_seq_len > 0 else None
        # self.system_instruction = (
        #     "Solve step by step. Then, on a new line, output only the final answer in the exact format: #### <number>."
        # )
        self.system_instruction = "You are a helpful assistant."
        self.use_chat_template = bool(getattr(self.tokenizer, "apply_chat_template", None))
        print(f"Using chat template: {self.use_chat_template}")

        assert split in ["train", "validation", "test"], f"Invalid split: {split}. Choose from ['train', 'validation', 'test']."
        split_map = {"train": "train", "validation": "test", "test": "test"}

        dataset = load_dataset(dataset_hf_path, config_name, split=split_map[split])
        if num_samples and num_samples > 0:
            num_samples = min(num_samples, len(dataset))
            dataset = dataset.select(range(num_samples))

        if split_map[split] == "train" and len(dataset) == 7473:
            print("GSM8K train split has 7473 samples; dropping one to keep 7472 for batch-16-compatible training.")
            dataset = dataset.select(range(7472))
        elif split_map[split] == "test" and len(dataset) == 1319:
            print("GSM8K test split has 1319 samples; dropping 7 to keep 1312 for batch-16-compatible evaluation.")
            dataset = dataset.select(range(1312))

        self.dataset = dataset.map(self.preprocess, batched=True)
        self.dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    def generate_prompt(self, question: str) -> str:
        template = (
            "Question: {question}\nAnswer:"
        )
        return template.format(question=question)

    def build_chat_messages(self, question: str, answer: str):
        messages = []
        if self.system_instruction:
            messages.append({"role": "system", "content": self.system_instruction})
        messages.append({"role": "user", "content": f"Question: {question.strip()}\nAnswer:"})
        messages.append({"role": "assistant", "content": answer.strip()})
        return messages

    def preprocess(self, examples):
        all_input_ids, all_attention_masks, all_labels = [], [], []

        for question, answer in zip(examples["question"], examples["answer"]):
            if self.use_chat_template:
                messages = self.build_chat_messages(question, answer)
                input_ids, attention_mask, labels = _encode_with_chat_template(
                    self.tokenizer,
                    messages,
                    max_seq_len=self.max_seq_len,
                )
            else:
                prompt = self.generate_prompt(question)
                eos_token = self.tokenizer.eos_token or ""
                full_text = prompt + answer.strip() + eos_token

                tokenized_full = _tokenize_text(
                    self.tokenizer,
                    full_text,
                    max_seq_len=self.max_seq_len,
                )

                tokenized_prompt = _tokenize_text(
                    self.tokenizer,
                    prompt,
                    max_seq_len=self.max_seq_len,
                )

                input_ids = tokenized_full["input_ids"]
                attention_mask = tokenized_full.get("attention_mask", [1] * len(input_ids))

                labels = input_ids.copy()
                prompt_len = min(len(tokenized_prompt["input_ids"]), len(labels))
                labels[:prompt_len] = [-100] * prompt_len

            if self.max_seq_len and len(input_ids) > self.max_seq_len:
                print(f"Warning: Input length {len(input_ids)} exceeds max length {self.max_seq_len}. Truncating.")
                input_ids = input_ids[:self.max_seq_len]
                attention_mask = attention_mask[:self.max_seq_len]
                labels = labels[:self.max_seq_len]

            all_input_ids.append(input_ids)
            all_attention_masks.append(attention_mask)
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


# Data collator to pad batches dynamically (if not using fixed-length padding from the tokenizer)
@dataclass
class DataCollatorForAlpacaChat(object):
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(instance["input_ids"]) for instance in instances],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(instance["labels"]) for instance in instances],
            batch_first=True,
            padding_value=-100
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(instance["attention_mask"]) for instance in instances],
            batch_first=True,
            padding_value=0
        )

        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )


class SFTDataModule():
    def __init__(self, tokenizer, split="train", max_seq_len=-1, num_samples=-1, dataset_name: str = "alpaca"):
        assert split in ["train", "validation", "test"]
        assert max_seq_len > 0 or max_seq_len == -1
        assert num_samples > 0 or num_samples == -1

        ds_name = (dataset_name or "alpaca").lower()
        print(f"Loading dataset '{ds_name}' for split: {split}...")

        if ds_name in ["alpaca", "alpaca-chat", "yahma/alpaca-cleaned", "alpaca_cleaned", "alpaca_clean"]:
            self.dataset = AlpacaChatDataset(
                tokenizer,
                split=split,
                max_seq_len=max_seq_len,
                num_samples=num_samples
            )
        elif ds_name in ["gsm8k", "openai/gsm8k", "gsm_8k", "gsm"]:
            self.dataset = GSM8KDataset(
                tokenizer,
                split=split,
                max_seq_len=max_seq_len,
                num_samples=num_samples,
                config_name="main"
            )
        elif ds_name in ["daring_anteater", "daring-anteater", "nvidia/daring-anteater", "nvidia/daring_anteater"]:
            if split == "test":
                raise ValueError("Daring-Anteater only supports train/validation splits in this pipeline.")
            self.dataset = DaringAnteaterDataset(
                tokenizer,
                split=split,
                max_seq_len=max_seq_len,
                num_samples=num_samples,
                dataset_hf_path="nvidia/Daring-Anteater",
            )
        else:
            raise ValueError(f"Unsupported dataset_name: {dataset_name}")

        print(f"Loaded dataset '{ds_name}' for split: {split}. Length: {len(self.dataset)}. Total tokens: {self.count_tokens()}")

        print("Building data collator...")
        self.data_collator = DataCollatorForAlpacaChat(tokenizer)
        print("Data collator built.")

    def count_tokens(self):
        total_tokens = 0
        for i in range(len(self.dataset)):
            sample = self.dataset[i]
            if isinstance(sample["input_ids"], torch.Tensor):
                count = sample["input_ids"].numel()
            else:
                count = len(sample["input_ids"])
            total_tokens += count
        return total_tokens
        