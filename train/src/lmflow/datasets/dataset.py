#!/usr/bin/env python
# coding=utf-8
"""This Python code defines a class Dataset with methods for initializing, loading,
and manipulating datasets from different backends such as Hugging Face and JSON.
 
The `Dataset` class includes methods for loading datasets from a dictionary and a Hugging
Face dataset, mapping datasets, and retrieving the backend dataset and arguments.
"""



# Importing necessary libraries and modules
import copy
import gc
import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from datasets import load_dataset
from datasets import Dataset as HFDataset
from tqdm import tqdm

from lmflow.args import DatasetArguments
from lmflow.utils.constants import (
    DATASET_DESCRIPTION_MAP,
    TEXT_ONLY_DATASET_DESCRIPTION,
    TEXT2TEXT_DATASET_DESCRIPTION,
    FLOAT_ONLY_DATASET_DESCRIPTION,
    INSTANCE_FIELDS_MAP,
)
from lmflow.utils.versioning import is_multimodal_available
from lmflow.utils.data_utils import get_dataset_type_fast, check_dataset_instances_key_fast
from lmflow.datasets.nemotron_records import (
    convert_nemotron_v2_record,
    is_nemotron_v2_record,
)

if is_multimodal_available():
    from .multi_modal_dataset import CustomMultiModalDataset


logger = logging.getLogger(__name__)


DATASET_TYPES = [
    "text_only",
    "text2text",
    "float_only",
    "image_text",
    "conversation",
    "paired_conversation",
    "paired_text_to_text",
    "text_to_textlist",
    "text_to_scored_textlist"
]

KEY_TYPE = "type"
KEY_INSTANCES = "instances"
KEY_SCORE = "score"

class Dataset:
    r"""
    Initializes the Dataset object with the given parameters.

    Parameters
    ------------
    data_args : DatasetArguments object.
        Contains the arguments required to load the dataset.

    backend : str,  default="huggingface"
        A string representing the dataset backend. Defaults to "huggingface".
    
    args : Optional.
        Positional arguments.
    
    kwargs : Optional.
        Keyword arguments.
    """
    def __init__(self, data_args: DatasetArguments=None, backend: str="huggingface", *args, **kwargs):
        self.data_args = data_args
        self.backend = backend
        self.backend_dataset = None
        self.type = None        # Original type of the dataset
        self.dataset_path = data_args.dataset_path
        self.preprocessed_manifest = None
        self._is_preprocessed = False

        if data_args.preprocessed_dataset_path is not None:
            if backend != "huggingface":
                raise ValueError(
                    "preprocessed_dataset_path requires the huggingface dataset backend."
                )
            from lmflow.datasets.preprocessed_dataset import load_preprocessed_dataset

            self.dataset_path = data_args.preprocessed_dataset_path
            self.backend_dataset, self.preprocessed_manifest = load_preprocessed_dataset(
                self.dataset_path,
                data_args=data_args,
            )
            self.type = "preprocessed"
            self._is_preprocessed = True
            logger.info(
                "Loaded %s final preprocessed training samples from %s.",
                len(self.backend_dataset),
                self.dataset_path,
            )
            return

        if data_args.dataset_path is None:
            return

        if backend == "huggingface":
            data_files = self._resolve_data_files(self.dataset_path)
            logger.info(f"Data files: \n{data_files}")

            if self._is_lmflow_json_dataset(data_files):
                # check if the dataset is in the correct format and get the dataset type (text_only, text2text, etc.)
                self._check_hf_json_format(data_files)
                # Load the dataset using the HuggingFace dataset library
                logger.info('Loading datasets')
                raw_dataset = load_dataset(
                    "json",
                    data_files=data_files,
                    field=KEY_INSTANCES,
                    split="train",
                    cache_dir=data_args.dataset_cache_dir,
                )
                raw_dataset = self._sample_hf_dataset_before_tokenization(raw_dataset)
                self.backend_dataset = raw_dataset
                self._check_instance_format()
            else:
                self._load_raw_dataset(data_files)
        elif backend == "json":
            # TODO (@Jiachun)
            pass
        elif backend == "custom_multi_modal":
            # FIXME refactor the backend name
            if not is_multimodal_available():
                raise ValueError(
                    'Multimodal not available. Please install via `pip install -e ".[multimodal]"`'
                )
            raw_dataset = CustomMultiModalDataset(self.dataset_path, data_args)
            self.backend_dataset = raw_dataset
        else:
            raise NotImplementedError(f'Unsupported dataset backend "{backend}"')

    
    def __len__(self):
        return len(self.backend_dataset)
    

    def _check_instance_format(self):
        """
        Checks if data (instances) have required fields. 
        Raises messages with hints if not matched.
        """
        fields = self.backend_dataset.features
        correct_fields = INSTANCE_FIELDS_MAP[self.type]
        if not set(correct_fields).issubset(set(fields)):
            raise ValueError(
                f'data instance fields incorrect'
                f' {list(correct_fields)} are required.'
            )


    def _resolve_data_files(self, dataset_path: str) -> List[str]:
        path = Path(dataset_path)
        if not path.exists():
            raise ValueError(f'Dataset path "{dataset_path}" does not exist.')

        if path.is_file():
            if path.suffix not in {".json", ".jsonl"}:
                raise ValueError(
                    f'Unsupported dataset file "{dataset_path}". Only ".json" and ".jsonl" are supported.'
                )
            return [path.absolute().as_posix()]

        json_files = sorted(path.glob("*.json"))
        if json_files:
            return [single_file.absolute().as_posix() for single_file in json_files]

        jsonl_files = sorted(path.glob("*.jsonl"))
        if jsonl_files:
            return [single_file.absolute().as_posix() for single_file in jsonl_files]

        recursive_json_files = sorted(path.rglob("*.json"))
        if recursive_json_files:
            return [single_file.absolute().as_posix() for single_file in recursive_json_files]

        recursive_jsonl_files = sorted(path.rglob("*.jsonl"))
        if recursive_jsonl_files:
            return [single_file.absolute().as_posix() for single_file in recursive_jsonl_files]

        raise ValueError(
            f'No dataset files were found under "{dataset_path}". Expected ".json" or ".jsonl" files.'
        )


    def _is_lmflow_json_dataset(self, data_files: List[str]) -> bool:
        if not data_files:
            return False

        for single_file in data_files:
            if Path(single_file).suffix != ".json":
                return False
            if not get_dataset_type_fast(single_file):
                return False
            if not check_dataset_instances_key_fast(single_file, KEY_INSTANCES):
                return False

        return True


    def _get_pretokenization_sample_size(self) -> Optional[int]:
        sample_size = getattr(self.data_args, "max_pretokenization_samples", None)
        if sample_size is None:
            return None
        if sample_size <= 0:
            raise ValueError("max_pretokenization_samples must be a positive integer.")
        return sample_size


    def _sample_hf_dataset_before_tokenization(self, dataset: HFDataset) -> HFDataset:
        sample_size = self._get_pretokenization_sample_size()
        if sample_size is None:
            return dataset

        target_size = min(len(dataset), sample_size)
        if target_size >= len(dataset):
            return dataset

        sample_seed = getattr(self.data_args, "pretokenization_sample_seed", 42)
        logger.info(
            "Randomly sampling %s raw examples out of %s before tokenization with seed=%s.",
            target_size,
            len(dataset),
            sample_seed,
        )
        return dataset.shuffle(seed=sample_seed).select(range(target_size))


    def _iter_records_from_file(self, file_path: str) -> Iterator[Dict[str, Any]]:
        suffix = Path(file_path).suffix
        with open(file_path, "r", encoding="utf-8") as fin:
            if suffix == ".jsonl":
                for line in fin:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
                return

            data = json.load(fin)

        if isinstance(data, dict):
            if KEY_INSTANCES in data and isinstance(data[KEY_INSTANCES], list):
                for record in data[KEY_INSTANCES]:
                    yield record
                return
            yield data
            return

        if isinstance(data, list):
            for record in data:
                yield record
            return

        raise ValueError(f'Unsupported JSON content in "{file_path}".')


    def _reservoir_sample_raw_records(
        self,
        data_files: List[str],
        sample_size: int,
        seed: int,
    ) -> Tuple[List[Dict[str, Any]], int]:
        rng = random.Random(seed)
        sampled_records: List[Dict[str, Any]] = []
        total_records = 0

        for single_file in tqdm(data_files, desc="Sampling raw records before tokenization"):
            for record in self._iter_records_from_file(single_file):
                total_records += 1
                if len(sampled_records) < sample_size:
                    sampled_records.append(record)
                    continue

                replace_index = rng.randrange(total_records)
                if replace_index < sample_size:
                    sampled_records[replace_index] = record

        return sampled_records, total_records


    def _get_pretokenization_sample_cache_path(
        self,
        data_files: List[str],
        sample_size: int,
        seed: int,
    ) -> Path:
        cache_root = self.data_args.dataset_cache_dir
        if cache_root is None:
            cache_root = Path.home() / ".cache" / "huggingface" / "datasets"
        else:
            cache_root = Path(cache_root)

        dataset_signature = "\n".join([self.dataset_path, *data_files, str(sample_size), str(seed)])
        dataset_hash = hashlib.sha1(dataset_signature.encode("utf-8")).hexdigest()
        return Path(cache_root) / "lmflow_pretokenization" / f"raw_sample_{dataset_hash}.jsonl"


    def _write_sampled_records_to_jsonl(
        self,
        sampled_records: List[Dict[str, Any]],
        sample_cache_path: Path,
    ) -> None:
        sample_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = sample_cache_path.with_name(f"{sample_cache_path.name}.tmp.{os.getpid()}")
        with open(tmp_path, "w", encoding="utf-8") as fout:
            for record in sampled_records:
                fout.write(json.dumps(record, ensure_ascii=False))
                fout.write("\n")
        os.replace(tmp_path, sample_cache_path)


    def _prepare_pretokenization_sample_file(
        self,
        data_files: List[str],
        sample_size: int,
        seed: int,
    ) -> Path:
        sample_cache_path = self._get_pretokenization_sample_cache_path(
            data_files=data_files,
            sample_size=sample_size,
            seed=seed,
        )
        if sample_cache_path.exists() and not self.data_args.overwrite_cache:
            logger.info("Reusing pre-tokenization sample file: %s", sample_cache_path)
            return sample_cache_path

        sampled_records, total_records = self._reservoir_sample_raw_records(
            data_files=data_files,
            sample_size=sample_size,
            seed=seed,
        )
        logger.info(
            "Sampled %s raw examples out of %s before conversion.",
            len(sampled_records),
            total_records,
        )
        self._write_sampled_records_to_jsonl(sampled_records, sample_cache_path)
        del sampled_records
        gc.collect()
        return sample_cache_path


    def _detect_raw_nemotron_source(self, sample_record: Optional[Dict[str, Any]]):
        """Return ``(label, converter)`` for a raw Nemotron record, else ``None``.

        v1 (``nvidia/Llama-Nemotron-Post-Training-Dataset``) records carry
        ``input``/``output``; v2 (``nvidia/Nemotron-Post-Training-Dataset-v2``)
        records carry a ``messages`` list plus ``generator``/``category``/
        ``reasoning`` metadata.  Both are converted to LMFlow ``conversation``
        instances on the fly; the v2 JSONL is normally produced by
        ``train_scripts/export_nemotron_v2_sft.py``.
        """
        if self._is_llama_nemotron_sft_record(sample_record):
            return (
                "LLaMA-Nemotron SFT (v1, input/output records)",
                self._convert_llama_nemotron_sft_example,
            )
        if self._is_nemotron_v2_sft_record(sample_record):
            return (
                "Nemotron-v2-style SFT (messages records; Nemotron v1/v2 or AM-Qwen3-Distilled exports)",
                self._convert_nemotron_v2_sft_example,
            )
        return None


    def _load_raw_dataset(self, data_files: List[str]) -> None:
        sample_record = self._peek_first_record(data_files[0])
        detected = self._detect_raw_nemotron_source(sample_record)
        if detected is None:
            raise ValueError(
                "Unsupported raw dataset format. The current v2 training path supports "
                "LMFlow JSON datasets, raw LLaMA-Nemotron SFT json/jsonl files "
                "(input/output records), and Nemotron-Post-Training-Dataset-v2 "
                "json/jsonl files (messages records)."
            )
        source_label, convert_example = detected
        logger.info(
            "Detected raw %s data. Converting it to LMFlow conversation format on the fly.",
            source_label,
        )

        sample_size = self._get_pretokenization_sample_size()
        if sample_size is not None:
            sample_seed = getattr(self.data_args, "pretokenization_sample_seed", 42)
            sample_cache_path = self._prepare_pretokenization_sample_file(
                data_files=data_files,
                sample_size=sample_size,
                seed=sample_seed,
            )
            raw_dataset = load_dataset(
                "json",
                data_files=[sample_cache_path.as_posix()],
                split="train",
                cache_dir=self.data_args.dataset_cache_dir,
            )
            description = f"Converting sampled {source_label} to conversation format"
        else:
            raw_dataset = load_dataset(
                "json",
                data_files=data_files,
                split="train",
                cache_dir=self.data_args.dataset_cache_dir,
            )
            raw_dataset = self._sample_hf_dataset_before_tokenization(raw_dataset)
            description = f"Converting {source_label} to conversation format"

        self.type = "conversation"
        self.backend_dataset = raw_dataset.map(
            convert_example,
            remove_columns=raw_dataset.column_names,
            desc=description,
        )
        self._check_instance_format()


    def _is_nemotron_v2_sft_record(self, record: Optional[Dict[str, Any]]) -> bool:
        return is_nemotron_v2_record(record)


    def _convert_nemotron_v2_sft_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        # Empty system prompts (every public v2 record has one) are dropped so
        # training prompts match inference prompts, which carry no system turn.
        # Assistant text, including ``<think>`` blocks, is passed through; the
        # ``qwen3`` conversation template renders empty and non-empty traces.
        return convert_nemotron_v2_record(example, drop_empty_system=True)


    def _peek_first_record(self, file_path: str) -> Optional[Dict[str, Any]]:
        suffix = Path(file_path).suffix
        with open(file_path, "r", encoding="utf-8") as fin:
            if suffix == ".jsonl":
                for line in fin:
                    line = line.strip()
                    if line:
                        return json.loads(line)
                return None

            data = json.load(fin)

        if isinstance(data, dict):
            if KEY_INSTANCES in data and isinstance(data[KEY_INSTANCES], list):
                return data[KEY_INSTANCES][0] if data[KEY_INSTANCES] else None
            return data
        if isinstance(data, list):
            return data[0] if data else None

        return None


    def _is_llama_nemotron_sft_record(self, record: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(record, dict):
            return False
        if KEY_TYPE in record or KEY_INSTANCES in record:
            return False
        if "input" not in record or "output" not in record:
            return False

        input_value = record["input"]
        output_value = record["output"]
        if not isinstance(input_value, (str, dict, list)):
            return False
        if not isinstance(output_value, (str, dict, list)):
            return False

        return True


    def _normalize_message_role(self, role: Optional[str]) -> str:
        role = (role or "user").lower()
        role_map = {
            "human": "user",
            "user": "user",
            "assistant": "assistant",
            "bot": "assistant",
            "gpt": "assistant",
            "model": "assistant",
            "system": "system",
            "tool": "tool",
            "function": "tool",
        }
        return role_map.get(role, role)


    def _normalize_message_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if content is None:
            return ""
        if isinstance(content, list):
            flattened_content = []
            for item in content:
                if isinstance(item, str):
                    flattened_content.append(item)
                elif isinstance(item, dict):
                    item_text = item.get("text", item.get("content"))
                    if item_text is not None:
                        flattened_content.append(str(item_text))
            if flattened_content:
                return "\n".join(flattened_content)
        return json.dumps(content, ensure_ascii=False)


    def _normalize_single_message(self, message: Any, default_role: str="user") -> Dict[str, str]:
        if isinstance(message, str):
            return {
                "role": self._normalize_message_role(default_role),
                "content": message,
            }

        if not isinstance(message, dict):
            return {
                "role": self._normalize_message_role(default_role),
                "content": self._normalize_message_content(message),
            }

        if "messages" in message:
            nested_messages = self._normalize_message_list(message["messages"])
            return nested_messages[0] if nested_messages else {
                "role": self._normalize_message_role(default_role),
                "content": "",
            }

        role = message.get("role", message.get("from", default_role))
        content = message.get("content", message.get("value", message.get("text", "")))
        return {
            "role": self._normalize_message_role(role),
            "content": self._normalize_message_content(content),
        }


    def _normalize_message_list(self, raw_messages: Any) -> List[Dict[str, str]]:
        if isinstance(raw_messages, str):
            return [self._normalize_single_message(raw_messages, default_role="user")]

        if isinstance(raw_messages, dict):
            if "messages" in raw_messages:
                return self._normalize_message_list(raw_messages["messages"])
            return [self._normalize_single_message(raw_messages, default_role="user")]

        if isinstance(raw_messages, list):
            normalized_messages = []
            for message in raw_messages:
                normalized_message = self._normalize_single_message(message, default_role="user")
                if normalized_message["content"] != "":
                    normalized_messages.append(normalized_message)
            return normalized_messages

        return [self._normalize_single_message(raw_messages, default_role="user")]


    def _normalize_output_message(self, raw_output: Any) -> Optional[Dict[str, str]]:
        if raw_output is None:
            return None

        if isinstance(raw_output, list):
            normalized_messages = self._normalize_message_list(raw_output)
            if not normalized_messages:
                return None
            final_message = normalized_messages[-1]
            final_message["role"] = "assistant"
            return final_message

        normalized_message = self._normalize_single_message(raw_output, default_role="assistant")
        normalized_message["role"] = "assistant"
        return normalized_message if normalized_message["content"] != "" else None


    def _convert_llama_nemotron_sft_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        messages = self._normalize_message_list(example["input"])
        output_message = self._normalize_output_message(example["output"])

        if output_message is not None:
            if messages and messages[-1]["role"] == "assistant":
                if messages[-1]["content"] != output_message["content"]:
                    messages[-1] = output_message
            else:
                messages.append(output_message)

        return {
            "messages": messages,
        }
            
    
    def _check_hf_json_format(self, data_files: List[str]):
        for single_file in tqdm(data_files, desc='Checking dataset keys'):
            # get type and check if it is consistent
            json_data_type = get_dataset_type_fast(single_file)
            if not json_data_type:
                raise ValueError(
                    f'"{KEY_TYPE}" must be provided to initialize a dataset,'
                    f' e.g.\n'
                    f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
                )
            if self.type is None:
                self.type = json_data_type
            elif self.type != json_data_type:
                raise ValueError(
                    'All task files must have same data types. Previous'
                    f' files have type "{self.type}", but in file'
                    f' {single_file}, it has type "{self.type}".'
                )
            # check if instances key is provided
            key_instances_exists_flag = check_dataset_instances_key_fast(single_file, KEY_INSTANCES)
            if not key_instances_exists_flag:
                raise ValueError(
                    f'"{KEY_INSTANCES}" must be provided to initialize a'
                    f' dataset, e.g.\n'
                    f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
                )


    def from_dict(self, dict_obj: dict, *args, **kwargs):
        r"""
        Create a Dataset object from a dictionary.

        Return a Dataset given a dict with format:
            {
                "type": TYPE,
                "instances": [
                    {
                        "key_1": VALUE_1.1,
                        "key_2": VALUE_1.2,
                        ...
                    },
                    {
                        "key_1": VALUE_2.1,
                        "key_2": VALUE_2.2,
                        ...
                    },
                    ...
                ]
            }

        Parameters
        -----------

        dict_obj : dict.
            A dictionary containing the dataset information.
        
        args : Optional.
            Positional arguments.
        
        kwargs : Optional.
            Keyword arguments.

        Returns
        ---------

        self : Dataset object.
        """
        if self.backend == "huggingface":
            if KEY_TYPE not in dict_obj:
                raise ValueError(
                    f'"{KEY_TYPE}" must be provided to initialize a dataset,'
                    f' e.g.\n'
                    f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
                )
            if KEY_INSTANCES not in dict_obj:
                raise ValueError(
                    f'"{KEY_INSTANCES}" must be provided to initialize a'
                    f' dataset, e.g.\n'
                    f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
                )

            self.type = dict_obj[KEY_TYPE]
            if not self.type in INSTANCE_FIELDS_MAP:
                raise ValueError(f'type "{self.type}" is not supported')

            correct_fields = INSTANCE_FIELDS_MAP[self.type]

            for i, instance in enumerate(dict_obj[KEY_INSTANCES]):
                fields = instance.keys()
                if not set(correct_fields).issubset(set(fields)):
                    raise ValueError(
                        f'data instance fields incorrect'
                        f' {list(correct_fields)} are required.'
                    )

            try:
                hf_dict = {}
                if len(dict_obj[KEY_INSTANCES]) > 0:
                    for key in dict_obj[KEY_INSTANCES][0].keys():
                        hf_dict[key] = [
                            instance[key] for instance in dict_obj[KEY_INSTANCES]
                        ]

                self.backend_dataset = HFDataset.from_dict(hf_dict, *args, **kwargs)
            except AttributeError as ex:
                raise ValueError(
                    f"Error occurs: {ex}. Failed to convert dict to"
                    f" \"{self.type}\" dataset," f" the standard format is as"
                    f" follows:\n"
                    f"    {DATASET_DESCRIPTION_MAP[self.type]}"
                )
            self._check_instance_format()

            return self
        elif self.backend == "dict":
            self.backend_dataset = dict_obj
            self.type = dict_obj[KEY_TYPE]
            return self
        else:
            raise NotImplementedError(
                f'Currently .from_dict is not supported for backend "{self.backend}"'
            )


    @classmethod
    def create_from_dict(cls, dict_obj, *args, **kwargs):
        r"""
        Returns
        --------

        Returns a Dataset object given a dict.
        """
        empty_data_args = DatasetArguments(dataset_path=None)
        dataset = Dataset(empty_data_args)
        return dataset.from_dict(dict_obj)


    def to_dict(self):
        r"""
        Returns
        ---------

        Return a dict represents the dataset:
            {
                "type": TYPE,
                "instances": [
                    {
                        "key_1": VALUE_1.1,
                        "key_2": VALUE_1.2,
                        ...
                    },
                    {
                        "key_1": VALUE_2.1,
                        "key_2": VALUE_2.2,
                        ...
                    },
                    ...
                ]
            }

        A python dict object represents the content of this dataset.
        """
        if self.backend == "huggingface":
            dict_obj = {}
            dict_obj[KEY_TYPE] = self.get_type()
            hf_dict = self.backend_dataset.to_dict()
            dict_obj[KEY_INSTANCES] = []

            first_key = None
            for key in hf_dict.keys():
                first_key = key
                break

            if first_key is not None:
                num_instances = len(hf_dict[first_key])
                dict_obj[KEY_INSTANCES] = [
                    {
                        key: hf_dict[key][i] for key in hf_dict.keys()
                    }
                    for i in range(num_instances)
                ]

            return dict_obj
        elif self.backend == "dict":
            dict_obj = self.backend_dataset
            return dict_obj
        else:
            raise NotImplementedError(
                f'Current .to_dict is not supported for backend "{self.backend}"'
            )


    def to_list(self):
        """Returns a list of instances."""
        if self.backend == "huggingface":
            instance_list = [self.backend_dataset.__getitem__(idx)
                             for idx in range(len(self.backend_dataset))]
            return instance_list
        elif self.backend == "dict":
            instance_list = copy.deepcopy(self.backend_dataset[KEY_INSTANCES])
            # TODO: should be a list of instances, instance should be huggingface datasets row format
            return instance_list
        else:
            raise NotImplementedError(
                f'Current .to_list is not supported for backend "{self.backend}"'
            )


    def map(self, *args, **kwargs):
        r"""
        Parameters
        ------------
        args : Optional.
            Positional arguments.
        
        kwargs : Optional.
            Keyword arguments.

        Returns
        ---------

        self : Dataset object.
        """
        # If the dataset uses Hugging Face as the backend, 
        # call the `map()` function of the Hugging Face backend dataset
        if self.backend == "huggingface":
            # Set the mapped dataset as the backend dataset of the current dataset
            mapped_backend_dataset = self.backend_dataset.map(*args, **kwargs)
            self.backend_dataset = mapped_backend_dataset
            return self
        else:
            # If the backend is not Hugging Face, raise a NotImplementedError
            raise NotImplementedError(
                f'Currently .map is not supported for backend "{self.backend}"'
            )


    def get_backend(self) -> Optional[str]:
        r"""
        Returns
        ---------

        self.backend
        """
        return self.backend


    def get_backend_dataset(self):
        r"""
        Returns
        ---------

        self.backend_dataset
        """
        return self.backend_dataset


    def get_fingerprint(self):
        r"""
        Returns
        ---------

        Fingerprint of the backend_dataset which controls the cache
        """
        return self.backend_dataset._fingerprint

    
    def get_data_args(self):
        r"""
        Returns
        ---------

        self.data_args
        """
        return self.data_args


    def get_type(self) -> str:
        r"""
        Returns
        ---------

        self.type
        """
        return self.type


    def is_preprocessed(self) -> bool:
        """Whether this object already contains final model-ready tensors."""
        return self._is_preprocessed


    def get_preprocessed_manifest(self) -> Optional[Dict[str, Any]]:
        """Return metadata associated with a final preprocessed dataset."""
        return self.preprocessed_manifest
    
    
    def save(
        self, 
        file_path: str, 
        format: str="json"
    ):
        r"""
        Save the dataset to a json file.

        Parameters
        ------------
        file_path : str.
            The path to the file where the dataset will be saved.
        """
        if format == "json":
            assert Path(file_path).suffix == ".json", "The file path must have a .json extension."
            with open(file_path, "w", encoding='utf-8') as fout:
                json.dump(self.to_dict(), fout, indent=4, ensure_ascii=False)
                
        else:
            logger.error(f"Unsupported format when saving the dataset: {format}.")
        
            
    def sample(self, n: int, seed: int=42):
        r"""
        Sample n instances from the dataset.

        Parameters
        ------------
        n : int.
            The number of instances to sample from the dataset.

        Returns
        ---------

        sample_dataset : Dataset object.
            A new dataset object containing the sampled instances.
        """
        if self.backend == "huggingface":
            sampled_dataset = self.backend_dataset.shuffle(seed=seed).select(range(n))
            output_dataset = self.create_from_dict(
                {
                    "type": self.get_type(),
                    "instances": [
                        {
                            col_name: sampled_dataset[col_name][i] for col_name in sampled_dataset.column_names
                        } for i in range(n)
                    ]
                }
            )
            return output_dataset
        else:
            raise NotImplementedError(
                f'Currently .sample is not supported for backend "{self.backend}"'
            )
            
            
    def train_test_split(self, test_size: float=0.2, shuffle: bool=True, seed: int=42):
        r"""
        Split the dataset into training and testing sets.

        Parameters
        ------------
        test_size : float, default=0.2.
            The proportion of the dataset that will be used for testing.

        Returns
        ---------

        train_dataset : Dataset object.
            A new dataset object containing the training instances.
        
        test_dataset : Dataset object.
            A new dataset object containing the testing instances.
        """
        if self.backend == "huggingface":
            splited = self.backend_dataset.train_test_split(
                test_size=test_size, shuffle=shuffle, seed=seed
            )
            train_dataset = self.create_from_dict(
                {
                    "type": self.get_type(),
                    "instances": [
                        {
                            col_name: splited["train"][col_name][i] for col_name in splited["train"].column_names
                        } for i in range(len(splited["train"]))
                    ]
                }
            )
            test_dataset = self.create_from_dict(
                {
                    "type": self.get_type(),
                    "instances": [
                        {
                            col_name: splited["test"][col_name][i] for col_name in splited["test"].column_names
                        } for i in range(len(splited["test"]))
                    ]
                }
            )
            return train_dataset, test_dataset
        else:
            raise NotImplementedError(
                f'Currently .train_test_split is not supported for backend "{self.backend}"'
            )
            
            
    def drop_instances(self, indices: list):
        r"""
        Drop instances from the dataset.

        Parameters
        ------------
        indices : list.
            A list of indices of the instances to drop from the dataset.
        """
        if self.backend == "huggingface":
            self.backend_dataset = self.backend_dataset.remove_indices(indices)
        else:
            raise NotImplementedError(
                f'Currently .drop_instances is not supported for backend "{self.backend}"'
            )
            
    
    def sanity_check(
        self, 
        drop_invalid: bool=True,
    ):
        r"""
        Perform a sanity check on the dataset.
        """
        if self.backend == "huggingface":
            self.hf_dataset_sanity_check(drop_invalid)
        else:
            raise NotImplementedError(
                f'Currently .sanity_check is not supported for backend "{self.backend}"'
            )
            
            
    def hf_dataset_sanity_check(
        self,
        drop_invalid: bool=True,
    ):
        r"""
        Perform a sanity check on the HuggingFace dataset.
        """
        if self.backend_dataset is None or len(self.backend_dataset) == 0:
            raise ValueError("Dataset is empty.")

        if self.type == 'text_to_textlist':
            num_output_per_instance = len(self.backend_dataset['output'][0])
            dataset_cache = self.backend_dataset.filter(lambda x: len(x['input'])!=0)
            dataset_cache = self.backend_dataset.filter(lambda x: len(x['output']) == num_output_per_instance)
            dataset_cache = self.backend_dataset.filter(lambda x: not all([len(output) == 0 for output in x['output']]))
            
            if len(dataset_cache) != len(self.backend_dataset):
                warning_info = (
                    f"Found {len(self.backend_dataset) - len(dataset_cache)} invalid instances "
                    "during hf_dataset_sanity_check, please check:\n"
                    "   1. length of input strings should not be empty\n"
                    "   2. length of output strings should not be all empty\n"
                    "   3. number of output strings should be consistent\n" # since we will use tensor reshape later
                )
                if drop_invalid:
                    self.backend_dataset = dataset_cache
                    logger.warning(warning_info+"Invalid instances are dropped.")
                else:
                    raise ValueError(warning_info)
        
        else:
            logger.warning(f"No sanity check for {self.type} dataset.")

# #!/usr/bin/env python
# # coding=utf-8
# """This Python code defines a class Dataset with methods for initializing, loading,
# and manipulating datasets from different backends such as Hugging Face and JSON.
 
# The `Dataset` class includes methods for loading datasets from a dictionary and a Hugging
# Face dataset, mapping datasets, and retrieving the backend dataset and arguments.
# """



# # Importing necessary libraries and modules
# import copy
# import json
# import logging
# import random
# from pathlib import Path
# from typing import Any, Dict, Iterator, List, Optional, Tuple

# from datasets import load_dataset
# from datasets import Dataset as HFDataset
# from tqdm import tqdm

# from lmflow.args import DatasetArguments
# from lmflow.utils.constants import (
#     DATASET_DESCRIPTION_MAP,
#     TEXT_ONLY_DATASET_DESCRIPTION,
#     TEXT2TEXT_DATASET_DESCRIPTION,
#     FLOAT_ONLY_DATASET_DESCRIPTION,
#     INSTANCE_FIELDS_MAP,
# )
# from lmflow.utils.versioning import is_multimodal_available
# from lmflow.utils.data_utils import get_dataset_type_fast, check_dataset_instances_key_fast

# if is_multimodal_available():
#     from .multi_modal_dataset import CustomMultiModalDataset


# logger = logging.getLogger(__name__)


# DATASET_TYPES = [
#     "text_only",
#     "text2text",
#     "float_only",
#     "image_text",
#     "conversation",
#     "paired_conversation",
#     "paired_text_to_text",
#     "text_to_textlist",
#     "text_to_scored_textlist"
# ]

# KEY_TYPE = "type"
# KEY_INSTANCES = "instances"
# KEY_SCORE = "score"

# class Dataset:
#     r"""
#     Initializes the Dataset object with the given parameters.

#     Parameters
#     ------------
#     data_args : DatasetArguments object.
#         Contains the arguments required to load the dataset.

#     backend : str,  default="huggingface"
#         A string representing the dataset backend. Defaults to "huggingface".
    
#     args : Optional.
#         Positional arguments.
    
#     kwargs : Optional.
#         Keyword arguments.
#     """
#     def __init__(self, data_args: DatasetArguments=None, backend: str="huggingface", *args, **kwargs):
#         self.data_args = data_args
#         self.backend = backend
#         self.backend_dataset = None
#         self.type = None        # Original type of the dataset
#         self.dataset_path = data_args.dataset_path

#         if data_args.dataset_path is None:
#             return

#         if backend == "huggingface":
#             data_files = self._resolve_data_files(self.dataset_path)
#             logger.info(f"Data files: \n{data_files}")

#             if self._is_lmflow_json_dataset(data_files):
#                 # check if the dataset is in the correct format and get the dataset type (text_only, text2text, etc.)
#                 self._check_hf_json_format(data_files)
#                 # Load the dataset using the HuggingFace dataset library
#                 logger.info('Loading datasets')
#                 raw_dataset = load_dataset(
#                     "json",
#                     data_files=data_files,
#                     field=KEY_INSTANCES,
#                     split="train",
#                     cache_dir=data_args.dataset_cache_dir,
#                 )
#                 raw_dataset = self._sample_hf_dataset_before_tokenization(raw_dataset)
#                 self.backend_dataset = raw_dataset
#                 self._check_instance_format()
#             else:
#                 self._load_raw_dataset(data_files)
#         elif backend == "json":
#             # TODO (@Jiachun)
#             pass
#         elif backend == "custom_multi_modal":
#             # FIXME refactor the backend name
#             if not is_multimodal_available():
#                 raise ValueError(
#                     'Multimodal not available. Please install via `pip install -e ".[multimodal]"`'
#                 )
#             raw_dataset = CustomMultiModalDataset(self.dataset_path, data_args)
#             self.backend_dataset = raw_dataset
#         else:
#             raise NotImplementedError(f'Unsupported dataset backend "{backend}"')

    
#     def __len__(self):
#         return len(self.backend_dataset)
    

#     def _check_instance_format(self):
#         """
#         Checks if data (instances) have required fields. 
#         Raises messages with hints if not matched.
#         """
#         fields = self.backend_dataset.features
#         correct_fields = INSTANCE_FIELDS_MAP[self.type]
#         if not set(correct_fields).issubset(set(fields)):
#             raise ValueError(
#                 f'data instance fields incorrect'
#                 f' {list(correct_fields)} are required.'
#             )


#     def _resolve_data_files(self, dataset_path: str) -> List[str]:
#         path = Path(dataset_path)
#         if not path.exists():
#             raise ValueError(f'Dataset path "{dataset_path}" does not exist.')

#         if path.is_file():
#             if path.suffix not in {".json", ".jsonl"}:
#                 raise ValueError(
#                     f'Unsupported dataset file "{dataset_path}". Only ".json" and ".jsonl" are supported.'
#                 )
#             return [path.absolute().as_posix()]

#         json_files = sorted(path.glob("*.json"))
#         if json_files:
#             return [single_file.absolute().as_posix() for single_file in json_files]

#         jsonl_files = sorted(path.glob("*.jsonl"))
#         if jsonl_files:
#             return [single_file.absolute().as_posix() for single_file in jsonl_files]

#         recursive_json_files = sorted(path.rglob("*.json"))
#         if recursive_json_files:
#             return [single_file.absolute().as_posix() for single_file in recursive_json_files]

#         recursive_jsonl_files = sorted(path.rglob("*.jsonl"))
#         if recursive_jsonl_files:
#             return [single_file.absolute().as_posix() for single_file in recursive_jsonl_files]

#         raise ValueError(
#             f'No dataset files were found under "{dataset_path}". Expected ".json" or ".jsonl" files.'
#         )


#     def _is_lmflow_json_dataset(self, data_files: List[str]) -> bool:
#         if not data_files:
#             return False

#         for single_file in data_files:
#             if Path(single_file).suffix != ".json":
#                 return False
#             if not get_dataset_type_fast(single_file):
#                 return False
#             if not check_dataset_instances_key_fast(single_file, KEY_INSTANCES):
#                 return False

#         return True


#     def _get_pretokenization_sample_size(self) -> Optional[int]:
#         sample_size = getattr(self.data_args, "max_pretokenization_samples", None)
#         if sample_size is None:
#             return None
#         if sample_size <= 0:
#             raise ValueError("max_pretokenization_samples must be a positive integer.")
#         return sample_size


#     def _sample_hf_dataset_before_tokenization(self, dataset: HFDataset) -> HFDataset:
#         sample_size = self._get_pretokenization_sample_size()
#         if sample_size is None:
#             return dataset

#         target_size = min(len(dataset), sample_size)
#         if target_size >= len(dataset):
#             return dataset

#         sample_seed = getattr(self.data_args, "pretokenization_sample_seed", 42)
#         logger.info(
#             "Randomly sampling %s raw examples out of %s before tokenization with seed=%s.",
#             target_size,
#             len(dataset),
#             sample_seed,
#         )
#         return dataset.shuffle(seed=sample_seed).select(range(target_size))


#     def _iter_records_from_file(self, file_path: str) -> Iterator[Dict[str, Any]]:
#         suffix = Path(file_path).suffix
#         with open(file_path, "r", encoding="utf-8") as fin:
#             if suffix == ".jsonl":
#                 for line in fin:
#                     line = line.strip()
#                     if line:
#                         yield json.loads(line)
#                 return

#             data = json.load(fin)

#         if isinstance(data, dict):
#             if KEY_INSTANCES in data and isinstance(data[KEY_INSTANCES], list):
#                 for record in data[KEY_INSTANCES]:
#                     yield record
#                 return
#             yield data
#             return

#         if isinstance(data, list):
#             for record in data:
#                 yield record
#             return

#         raise ValueError(f'Unsupported JSON content in "{file_path}".')


#     def _reservoir_sample_raw_records(
#         self,
#         data_files: List[str],
#         sample_size: int,
#         seed: int,
#     ) -> Tuple[List[Dict[str, Any]], int]:
#         rng = random.Random(seed)
#         sampled_records: List[Dict[str, Any]] = []
#         total_records = 0

#         for single_file in tqdm(data_files, desc="Sampling raw records before tokenization"):
#             for record in self._iter_records_from_file(single_file):
#                 total_records += 1
#                 if len(sampled_records) < sample_size:
#                     sampled_records.append(record)
#                     continue

#                 replace_index = rng.randrange(total_records)
#                 if replace_index < sample_size:
#                     sampled_records[replace_index] = record

#         return sampled_records, total_records


#     def _load_raw_dataset(self, data_files: List[str]) -> None:
#         sample_record = self._peek_first_record(data_files[0])

#         if self._is_llama_nemotron_sft_record(sample_record):
#             logger.info(
#                 "Detected raw LLaMA-Nemotron SFT data. Converting it to LMFlow conversation format on the fly."
#             )
#             sample_size = self._get_pretokenization_sample_size()
#             if sample_size is not None:
#                 sample_seed = getattr(self.data_args, "pretokenization_sample_seed", 42)
#                 sampled_records, total_records = self._reservoir_sample_raw_records(
#                     data_files=data_files,
#                     sample_size=sample_size,
#                     seed=sample_seed,
#                 )
#                 logger.info(
#                     "Sampled %s raw examples out of %s before conversion.",
#                     len(sampled_records),
#                     total_records,
#                 )
#                 self.type = "conversation"
#                 converted_examples = [
#                     self._convert_llama_nemotron_sft_example(example)
#                     for example in tqdm(
#                         sampled_records,
#                         desc="Converting sampled LLaMA-Nemotron SFT to conversation format",
#                     )
#                 ]
#                 self.backend_dataset = HFDataset.from_list(converted_examples)
#                 self._check_instance_format()
#                 return

#             raw_dataset = load_dataset(
#                 "json",
#                 data_files=data_files,
#                 split="train",
#                 cache_dir=self.data_args.dataset_cache_dir,
#             )
#             raw_dataset = self._sample_hf_dataset_before_tokenization(raw_dataset)
#             self.type = "conversation"
#             self.backend_dataset = raw_dataset.map(
#                 self._convert_llama_nemotron_sft_example,
#                 remove_columns=raw_dataset.column_names,
#                 desc="Converting LLaMA-Nemotron SFT to conversation format",
#             )
#             self._check_instance_format()
#             return

#         raise ValueError(
#             "Unsupported raw dataset format. The current v2 training path supports "
#             "LMFlow JSON datasets and raw LLaMA-Nemotron SFT json/jsonl files."
#         )


#     def _peek_first_record(self, file_path: str) -> Optional[Dict[str, Any]]:
#         suffix = Path(file_path).suffix
#         with open(file_path, "r", encoding="utf-8") as fin:
#             if suffix == ".jsonl":
#                 for line in fin:
#                     line = line.strip()
#                     if line:
#                         return json.loads(line)
#                 return None

#             data = json.load(fin)

#         if isinstance(data, dict):
#             if KEY_INSTANCES in data and isinstance(data[KEY_INSTANCES], list):
#                 return data[KEY_INSTANCES][0] if data[KEY_INSTANCES] else None
#             return data
#         if isinstance(data, list):
#             return data[0] if data else None

#         return None


#     def _is_llama_nemotron_sft_record(self, record: Optional[Dict[str, Any]]) -> bool:
#         if not isinstance(record, dict):
#             return False
#         if KEY_TYPE in record or KEY_INSTANCES in record:
#             return False
#         if "input" not in record or "output" not in record:
#             return False

#         input_value = record["input"]
#         output_value = record["output"]
#         if not isinstance(input_value, (str, dict, list)):
#             return False
#         if not isinstance(output_value, (str, dict, list)):
#             return False

#         return True


#     def _normalize_message_role(self, role: Optional[str]) -> str:
#         role = (role or "user").lower()
#         role_map = {
#             "human": "user",
#             "user": "user",
#             "assistant": "assistant",
#             "bot": "assistant",
#             "gpt": "assistant",
#             "model": "assistant",
#             "system": "system",
#             "tool": "tool",
#             "function": "tool",
#         }
#         return role_map.get(role, role)


#     def _normalize_message_content(self, content: Any) -> str:
#         if isinstance(content, str):
#             return content
#         if content is None:
#             return ""
#         if isinstance(content, list):
#             flattened_content = []
#             for item in content:
#                 if isinstance(item, str):
#                     flattened_content.append(item)
#                 elif isinstance(item, dict):
#                     item_text = item.get("text", item.get("content"))
#                     if item_text is not None:
#                         flattened_content.append(str(item_text))
#             if flattened_content:
#                 return "\n".join(flattened_content)
#         return json.dumps(content, ensure_ascii=False)


#     def _normalize_single_message(self, message: Any, default_role: str="user") -> Dict[str, str]:
#         if isinstance(message, str):
#             return {
#                 "role": self._normalize_message_role(default_role),
#                 "content": message,
#             }

#         if not isinstance(message, dict):
#             return {
#                 "role": self._normalize_message_role(default_role),
#                 "content": self._normalize_message_content(message),
#             }

#         if "messages" in message:
#             nested_messages = self._normalize_message_list(message["messages"])
#             return nested_messages[0] if nested_messages else {
#                 "role": self._normalize_message_role(default_role),
#                 "content": "",
#             }

#         role = message.get("role", message.get("from", default_role))
#         content = message.get("content", message.get("value", message.get("text", "")))
#         return {
#             "role": self._normalize_message_role(role),
#             "content": self._normalize_message_content(content),
#         }


#     def _normalize_message_list(self, raw_messages: Any) -> List[Dict[str, str]]:
#         if isinstance(raw_messages, str):
#             return [self._normalize_single_message(raw_messages, default_role="user")]

#         if isinstance(raw_messages, dict):
#             if "messages" in raw_messages:
#                 return self._normalize_message_list(raw_messages["messages"])
#             return [self._normalize_single_message(raw_messages, default_role="user")]

#         if isinstance(raw_messages, list):
#             normalized_messages = []
#             for message in raw_messages:
#                 normalized_message = self._normalize_single_message(message, default_role="user")
#                 if normalized_message["content"] != "":
#                     normalized_messages.append(normalized_message)
#             return normalized_messages

#         return [self._normalize_single_message(raw_messages, default_role="user")]


#     def _normalize_output_message(self, raw_output: Any) -> Optional[Dict[str, str]]:
#         if raw_output is None:
#             return None

#         if isinstance(raw_output, list):
#             normalized_messages = self._normalize_message_list(raw_output)
#             if not normalized_messages:
#                 return None
#             final_message = normalized_messages[-1]
#             final_message["role"] = "assistant"
#             return final_message

#         normalized_message = self._normalize_single_message(raw_output, default_role="assistant")
#         normalized_message["role"] = "assistant"
#         return normalized_message if normalized_message["content"] != "" else None


#     def _convert_llama_nemotron_sft_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
#         messages = self._normalize_message_list(example["input"])
#         output_message = self._normalize_output_message(example["output"])

#         if output_message is not None:
#             if messages and messages[-1]["role"] == "assistant":
#                 if messages[-1]["content"] != output_message["content"]:
#                     messages[-1] = output_message
#             else:
#                 messages.append(output_message)

#         return {
#             "messages": messages,
#         }
            
    
#     def _check_hf_json_format(self, data_files: List[str]):
#         for single_file in tqdm(data_files, desc='Checking dataset keys'):
#             # get type and check if it is consistent
#             json_data_type = get_dataset_type_fast(single_file)
#             if not json_data_type:
#                 raise ValueError(
#                     f'"{KEY_TYPE}" must be provided to initialize a dataset,'
#                     f' e.g.\n'
#                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
#                 )
#             if self.type is None:
#                 self.type = json_data_type
#             elif self.type != json_data_type:
#                 raise ValueError(
#                     'All task files must have same data types. Previous'
#                     f' files have type "{self.type}", but in file'
#                     f' {single_file}, it has type "{self.type}".'
#                 )
#             # check if instances key is provided
#             key_instances_exists_flag = check_dataset_instances_key_fast(single_file, KEY_INSTANCES)
#             if not key_instances_exists_flag:
#                 raise ValueError(
#                     f'"{KEY_INSTANCES}" must be provided to initialize a'
#                     f' dataset, e.g.\n'
#                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
#                 )


#     def from_dict(self, dict_obj: dict, *args, **kwargs):
#         r"""
#         Create a Dataset object from a dictionary.

#         Return a Dataset given a dict with format:
#             {
#                 "type": TYPE,
#                 "instances": [
#                     {
#                         "key_1": VALUE_1.1,
#                         "key_2": VALUE_1.2,
#                         ...
#                     },
#                     {
#                         "key_1": VALUE_2.1,
#                         "key_2": VALUE_2.2,
#                         ...
#                     },
#                     ...
#                 ]
#             }

#         Parameters
#         -----------

#         dict_obj : dict.
#             A dictionary containing the dataset information.
        
#         args : Optional.
#             Positional arguments.
        
#         kwargs : Optional.
#             Keyword arguments.

#         Returns
#         ---------

#         self : Dataset object.
#         """
#         if self.backend == "huggingface":
#             if KEY_TYPE not in dict_obj:
#                 raise ValueError(
#                     f'"{KEY_TYPE}" must be provided to initialize a dataset,'
#                     f' e.g.\n'
#                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
#                 )
#             if KEY_INSTANCES not in dict_obj:
#                 raise ValueError(
#                     f'"{KEY_INSTANCES}" must be provided to initialize a'
#                     f' dataset, e.g.\n'
#                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
#                 )

#             self.type = dict_obj[KEY_TYPE]
#             if not self.type in INSTANCE_FIELDS_MAP:
#                 raise ValueError(f'type "{self.type}" is not supported')

#             correct_fields = INSTANCE_FIELDS_MAP[self.type]

#             for i, instance in enumerate(dict_obj[KEY_INSTANCES]):
#                 fields = instance.keys()
#                 if not set(correct_fields).issubset(set(fields)):
#                     raise ValueError(
#                         f'data instance fields incorrect'
#                         f' {list(correct_fields)} are required.'
#                     )

#             try:
#                 hf_dict = {}
#                 if len(dict_obj[KEY_INSTANCES]) > 0:
#                     for key in dict_obj[KEY_INSTANCES][0].keys():
#                         hf_dict[key] = [
#                             instance[key] for instance in dict_obj[KEY_INSTANCES]
#                         ]

#                 self.backend_dataset = HFDataset.from_dict(hf_dict, *args, **kwargs)
#             except AttributeError as ex:
#                 raise ValueError(
#                     f"Error occurs: {ex}. Failed to convert dict to"
#                     f" \"{self.type}\" dataset," f" the standard format is as"
#                     f" follows:\n"
#                     f"    {DATASET_DESCRIPTION_MAP[self.type]}"
#                 )
#             self._check_instance_format()

#             return self
#         elif self.backend == "dict":
#             self.backend_dataset = dict_obj
#             self.type = dict_obj[KEY_TYPE]
#             return self
#         else:
#             raise NotImplementedError(
#                 f'Currently .from_dict is not supported for backend "{self.backend}"'
#             )


#     @classmethod
#     def create_from_dict(cls, dict_obj, *args, **kwargs):
#         r"""
#         Returns
#         --------

#         Returns a Dataset object given a dict.
#         """
#         empty_data_args = DatasetArguments(dataset_path=None)
#         dataset = Dataset(empty_data_args)
#         return dataset.from_dict(dict_obj)


#     def to_dict(self):
#         r"""
#         Returns
#         ---------

#         Return a dict represents the dataset:
#             {
#                 "type": TYPE,
#                 "instances": [
#                     {
#                         "key_1": VALUE_1.1,
#                         "key_2": VALUE_1.2,
#                         ...
#                     },
#                     {
#                         "key_1": VALUE_2.1,
#                         "key_2": VALUE_2.2,
#                         ...
#                     },
#                     ...
#                 ]
#             }

#         A python dict object represents the content of this dataset.
#         """
#         if self.backend == "huggingface":
#             dict_obj = {}
#             dict_obj[KEY_TYPE] = self.get_type()
#             hf_dict = self.backend_dataset.to_dict()
#             dict_obj[KEY_INSTANCES] = []

#             first_key = None
#             for key in hf_dict.keys():
#                 first_key = key
#                 break

#             if first_key is not None:
#                 num_instances = len(hf_dict[first_key])
#                 dict_obj[KEY_INSTANCES] = [
#                     {
#                         key: hf_dict[key][i] for key in hf_dict.keys()
#                     }
#                     for i in range(num_instances)
#                 ]

#             return dict_obj
#         elif self.backend == "dict":
#             dict_obj = self.backend_dataset
#             return dict_obj
#         else:
#             raise NotImplementedError(
#                 f'Current .to_dict is not supported for backend "{self.backend}"'
#             )


#     def to_list(self):
#         """Returns a list of instances."""
#         if self.backend == "huggingface":
#             instance_list = [self.backend_dataset.__getitem__(idx)
#                              for idx in range(len(self.backend_dataset))]
#             return instance_list
#         elif self.backend == "dict":
#             instance_list = copy.deepcopy(self.backend_dataset[KEY_INSTANCES])
#             # TODO: should be a list of instances, instance should be huggingface datasets row format
#             return instance_list
#         else:
#             raise NotImplementedError(
#                 f'Current .to_list is not supported for backend "{self.backend}"'
#             )


#     def map(self, *args, **kwargs):
#         r"""
#         Parameters
#         ------------
#         args : Optional.
#             Positional arguments.
        
#         kwargs : Optional.
#             Keyword arguments.

#         Returns
#         ---------

#         self : Dataset object.
#         """
#         # If the dataset uses Hugging Face as the backend, 
#         # call the `map()` function of the Hugging Face backend dataset
#         if self.backend == "huggingface":
#             # Set the mapped dataset as the backend dataset of the current dataset
#             mapped_backend_dataset = self.backend_dataset.map(*args, **kwargs)
#             self.backend_dataset = mapped_backend_dataset
#             return self
#         else:
#             # If the backend is not Hugging Face, raise a NotImplementedError
#             raise NotImplementedError(
#                 f'Currently .map is not supported for backend "{self.backend}"'
#             )


#     def get_backend(self) -> Optional[str]:
#         r"""
#         Returns
#         ---------

#         self.backend
#         """
#         return self.backend


#     def get_backend_dataset(self):
#         r"""
#         Returns
#         ---------

#         self.backend_dataset
#         """
#         return self.backend_dataset


#     def get_fingerprint(self):
#         r"""
#         Returns
#         ---------

#         Fingerprint of the backend_dataset which controls the cache
#         """
#         return self.backend_dataset._fingerprint

    
#     def get_data_args(self):
#         r"""
#         Returns
#         ---------

#         self.data_args
#         """
#         return self.data_args


#     def get_type(self) -> str:
#         r"""
#         Returns
#         ---------

#         self.type
#         """
#         return self.type
    
    
#     def save(
#         self, 
#         file_path: str, 
#         format: str="json"
#     ):
#         r"""
#         Save the dataset to a json file.

#         Parameters
#         ------------
#         file_path : str.
#             The path to the file where the dataset will be saved.
#         """
#         if format == "json":
#             assert Path(file_path).suffix == ".json", "The file path must have a .json extension."
#             with open(file_path, "w", encoding='utf-8') as fout:
#                 json.dump(self.to_dict(), fout, indent=4, ensure_ascii=False)
                
#         else:
#             logger.error(f"Unsupported format when saving the dataset: {format}.")
        
            
#     def sample(self, n: int, seed: int=42):
#         r"""
#         Sample n instances from the dataset.

#         Parameters
#         ------------
#         n : int.
#             The number of instances to sample from the dataset.

#         Returns
#         ---------

#         sample_dataset : Dataset object.
#             A new dataset object containing the sampled instances.
#         """
#         if self.backend == "huggingface":
#             sampled_dataset = self.backend_dataset.shuffle(seed=seed).select(range(n))
#             output_dataset = self.create_from_dict(
#                 {
#                     "type": self.get_type(),
#                     "instances": [
#                         {
#                             col_name: sampled_dataset[col_name][i] for col_name in sampled_dataset.column_names
#                         } for i in range(n)
#                     ]
#                 }
#             )
#             return output_dataset
#         else:
#             raise NotImplementedError(
#                 f'Currently .sample is not supported for backend "{self.backend}"'
#             )
            
            
#     def train_test_split(self, test_size: float=0.2, shuffle: bool=True, seed: int=42):
#         r"""
#         Split the dataset into training and testing sets.

#         Parameters
#         ------------
#         test_size : float, default=0.2.
#             The proportion of the dataset that will be used for testing.

#         Returns
#         ---------

#         train_dataset : Dataset object.
#             A new dataset object containing the training instances.
        
#         test_dataset : Dataset object.
#             A new dataset object containing the testing instances.
#         """
#         if self.backend == "huggingface":
#             splited = self.backend_dataset.train_test_split(
#                 test_size=test_size, shuffle=shuffle, seed=seed
#             )
#             train_dataset = self.create_from_dict(
#                 {
#                     "type": self.get_type(),
#                     "instances": [
#                         {
#                             col_name: splited["train"][col_name][i] for col_name in splited["train"].column_names
#                         } for i in range(len(splited["train"]))
#                     ]
#                 }
#             )
#             test_dataset = self.create_from_dict(
#                 {
#                     "type": self.get_type(),
#                     "instances": [
#                         {
#                             col_name: splited["test"][col_name][i] for col_name in splited["test"].column_names
#                         } for i in range(len(splited["test"]))
#                     ]
#                 }
#             )
#             return train_dataset, test_dataset
#         else:
#             raise NotImplementedError(
#                 f'Currently .train_test_split is not supported for backend "{self.backend}"'
#             )
            
            
#     def drop_instances(self, indices: list):
#         r"""
#         Drop instances from the dataset.

#         Parameters
#         ------------
#         indices : list.
#             A list of indices of the instances to drop from the dataset.
#         """
#         if self.backend == "huggingface":
#             self.backend_dataset = self.backend_dataset.remove_indices(indices)
#         else:
#             raise NotImplementedError(
#                 f'Currently .drop_instances is not supported for backend "{self.backend}"'
#             )
            
    
#     def sanity_check(
#         self, 
#         drop_invalid: bool=True,
#     ):
#         r"""
#         Perform a sanity check on the dataset.
#         """
#         if self.backend == "huggingface":
#             self.hf_dataset_sanity_check(drop_invalid)
#         else:
#             raise NotImplementedError(
#                 f'Currently .sanity_check is not supported for backend "{self.backend}"'
#             )
            
            
#     def hf_dataset_sanity_check(
#         self,
#         drop_invalid: bool=True,
#     ):
#         r"""
#         Perform a sanity check on the HuggingFace dataset.
#         """
#         if self.backend_dataset is None or len(self.backend_dataset) == 0:
#             raise ValueError("Dataset is empty.")

#         if self.type == 'text_to_textlist':
#             num_output_per_instance = len(self.backend_dataset['output'][0])
#             dataset_cache = self.backend_dataset.filter(lambda x: len(x['input'])!=0)
#             dataset_cache = self.backend_dataset.filter(lambda x: len(x['output']) == num_output_per_instance)
#             dataset_cache = self.backend_dataset.filter(lambda x: not all([len(output) == 0 for output in x['output']]))
            
#             if len(dataset_cache) != len(self.backend_dataset):
#                 warning_info = (
#                     f"Found {len(self.backend_dataset) - len(dataset_cache)} invalid instances "
#                     "during hf_dataset_sanity_check, please check:\n"
#                     "   1. length of input strings should not be empty\n"
#                     "   2. length of output strings should not be all empty\n"
#                     "   3. number of output strings should be consistent\n" # since we will use tensor reshape later
#                 )
#                 if drop_invalid:
#                     self.backend_dataset = dataset_cache
#                     logger.warning(warning_info+"Invalid instances are dropped.")
#                 else:
#                     raise ValueError(warning_info)
        
#         else:
#             logger.warning(f"No sanity check for {self.type} dataset.")

# # #!/usr/bin/env python
# # # coding=utf-8
# # """This Python code defines a class Dataset with methods for initializing, loading,
# # and manipulating datasets from different backends such as Hugging Face and JSON.
 
# # The `Dataset` class includes methods for loading datasets from a dictionary and a Hugging
# # Face dataset, mapping datasets, and retrieving the backend dataset and arguments.
# # """



# # # Importing necessary libraries and modules
# # import copy
# # import json
# # import logging
# # from pathlib import Path
# # from typing import Any, Dict, List, Optional

# # from datasets import load_dataset
# # from datasets import Dataset as HFDataset
# # from tqdm import tqdm

# # from lmflow.args import DatasetArguments
# # from lmflow.utils.constants import (
# #     DATASET_DESCRIPTION_MAP,
# #     TEXT_ONLY_DATASET_DESCRIPTION,
# #     TEXT2TEXT_DATASET_DESCRIPTION,
# #     FLOAT_ONLY_DATASET_DESCRIPTION,
# #     INSTANCE_FIELDS_MAP,
# # )
# # from lmflow.utils.versioning import is_multimodal_available
# # from lmflow.utils.data_utils import get_dataset_type_fast, check_dataset_instances_key_fast

# # if is_multimodal_available():
# #     from .multi_modal_dataset import CustomMultiModalDataset


# # logger = logging.getLogger(__name__)


# # DATASET_TYPES = [
# #     "text_only",
# #     "text2text",
# #     "float_only",
# #     "image_text",
# #     "conversation",
# #     "paired_conversation",
# #     "paired_text_to_text",
# #     "text_to_textlist",
# #     "text_to_scored_textlist"
# # ]

# # KEY_TYPE = "type"
# # KEY_INSTANCES = "instances"
# # KEY_SCORE = "score"

# # class Dataset:
# #     r"""
# #     Initializes the Dataset object with the given parameters.

# #     Parameters
# #     ------------
# #     data_args : DatasetArguments object.
# #         Contains the arguments required to load the dataset.

# #     backend : str,  default="huggingface"
# #         A string representing the dataset backend. Defaults to "huggingface".
    
# #     args : Optional.
# #         Positional arguments.
    
# #     kwargs : Optional.
# #         Keyword arguments.
# #     """
# #     def __init__(self, data_args: DatasetArguments=None, backend: str="huggingface", *args, **kwargs):
# #         self.data_args = data_args
# #         self.backend = backend
# #         self.backend_dataset = None
# #         self.type = None        # Original type of the dataset
# #         self.dataset_path = data_args.dataset_path

# #         if data_args.dataset_path is None:
# #             return

# #         if backend == "huggingface":
# #             data_files = self._resolve_data_files(self.dataset_path)
# #             logger.info(f"Data files: \n{data_files}")

# #             if self._is_lmflow_json_dataset(data_files):
# #                 # check if the dataset is in the correct format and get the dataset type (text_only, text2text, etc.)
# #                 self._check_hf_json_format(data_files)
# #                 # Load the dataset using the HuggingFace dataset library
# #                 logger.info('Loading datasets')
# #                 raw_dataset = load_dataset(
# #                     "json",
# #                     data_files=data_files,
# #                     field=KEY_INSTANCES,
# #                     split="train",
# #                     cache_dir=data_args.dataset_cache_dir,
# #                 )
# #                 self.backend_dataset = raw_dataset
# #                 self._check_instance_format()
# #             else:
# #                 self._load_raw_dataset(data_files)
# #         elif backend == "json":
# #             # TODO (@Jiachun)
# #             pass
# #         elif backend == "custom_multi_modal":
# #             # FIXME refactor the backend name
# #             if not is_multimodal_available():
# #                 raise ValueError(
# #                     'Multimodal not available. Please install via `pip install -e ".[multimodal]"`'
# #                 )
# #             raw_dataset = CustomMultiModalDataset(self.dataset_path, data_args)
# #             self.backend_dataset = raw_dataset
# #         else:
# #             raise NotImplementedError(f'Unsupported dataset backend "{backend}"')

    
# #     def __len__(self):
# #         return len(self.backend_dataset)
    

# #     def _check_instance_format(self):
# #         """
# #         Checks if data (instances) have required fields. 
# #         Raises messages with hints if not matched.
# #         """
# #         fields = self.backend_dataset.features
# #         correct_fields = INSTANCE_FIELDS_MAP[self.type]
# #         if not set(correct_fields).issubset(set(fields)):
# #             raise ValueError(
# #                 f'data instance fields incorrect'
# #                 f' {list(correct_fields)} are required.'
# #             )


# #     def _resolve_data_files(self, dataset_path: str) -> List[str]:
# #         path = Path(dataset_path)
# #         if not path.exists():
# #             raise ValueError(f'Dataset path "{dataset_path}" does not exist.')

# #         if path.is_file():
# #             if path.suffix not in {".json", ".jsonl"}:
# #                 raise ValueError(
# #                     f'Unsupported dataset file "{dataset_path}". Only ".json" and ".jsonl" are supported.'
# #                 )
# #             return [path.absolute().as_posix()]

# #         json_files = sorted(path.glob("*.json"))
# #         if json_files:
# #             return [single_file.absolute().as_posix() for single_file in json_files]

# #         jsonl_files = sorted(path.glob("*.jsonl"))
# #         if jsonl_files:
# #             return [single_file.absolute().as_posix() for single_file in jsonl_files]

# #         recursive_json_files = sorted(path.rglob("*.json"))
# #         if recursive_json_files:
# #             return [single_file.absolute().as_posix() for single_file in recursive_json_files]

# #         recursive_jsonl_files = sorted(path.rglob("*.jsonl"))
# #         if recursive_jsonl_files:
# #             return [single_file.absolute().as_posix() for single_file in recursive_jsonl_files]

# #         raise ValueError(
# #             f'No dataset files were found under "{dataset_path}". Expected ".json" or ".jsonl" files.'
# #         )


# #     def _is_lmflow_json_dataset(self, data_files: List[str]) -> bool:
# #         if not data_files:
# #             return False

# #         for single_file in data_files:
# #             if Path(single_file).suffix != ".json":
# #                 return False
# #             if not get_dataset_type_fast(single_file):
# #                 return False
# #             if not check_dataset_instances_key_fast(single_file, KEY_INSTANCES):
# #                 return False

# #         return True


# #     def _load_raw_dataset(self, data_files: List[str]) -> None:
# #         sample_record = self._peek_first_record(data_files[0])

# #         if self._is_llama_nemotron_sft_record(sample_record):
# #             logger.info(
# #                 "Detected raw LLaMA-Nemotron SFT data. Converting it to LMFlow conversation format on the fly."
# #             )
# #             raw_dataset = load_dataset(
# #                 "json",
# #                 data_files=data_files,
# #                 split="train",
# #                 cache_dir=self.data_args.dataset_cache_dir,
# #             )
# #             self.type = "conversation"
# #             self.backend_dataset = raw_dataset.map(
# #                 self._convert_llama_nemotron_sft_example,
# #                 remove_columns=raw_dataset.column_names,
# #                 desc="Converting LLaMA-Nemotron SFT to conversation format",
# #             )
# #             self._check_instance_format()
# #             return

# #         raise ValueError(
# #             "Unsupported raw dataset format. The current v2 training path supports "
# #             "LMFlow JSON datasets and raw LLaMA-Nemotron SFT json/jsonl files."
# #         )


# #     def _peek_first_record(self, file_path: str) -> Optional[Dict[str, Any]]:
# #         suffix = Path(file_path).suffix
# #         with open(file_path, "r", encoding="utf-8") as fin:
# #             if suffix == ".jsonl":
# #                 for line in fin:
# #                     line = line.strip()
# #                     if line:
# #                         return json.loads(line)
# #                 return None

# #             data = json.load(fin)

# #         if isinstance(data, dict):
# #             if KEY_INSTANCES in data and isinstance(data[KEY_INSTANCES], list):
# #                 return data[KEY_INSTANCES][0] if data[KEY_INSTANCES] else None
# #             return data
# #         if isinstance(data, list):
# #             return data[0] if data else None

# #         return None


# #     def _is_llama_nemotron_sft_record(self, record: Optional[Dict[str, Any]]) -> bool:
# #         if not isinstance(record, dict):
# #             return False
# #         if KEY_TYPE in record or KEY_INSTANCES in record:
# #             return False
# #         if "input" not in record or "output" not in record:
# #             return False

# #         input_value = record["input"]
# #         output_value = record["output"]
# #         if not isinstance(input_value, (str, dict, list)):
# #             return False
# #         if not isinstance(output_value, (str, dict, list)):
# #             return False

# #         return True


# #     def _normalize_message_role(self, role: Optional[str]) -> str:
# #         role = (role or "user").lower()
# #         role_map = {
# #             "human": "user",
# #             "user": "user",
# #             "assistant": "assistant",
# #             "bot": "assistant",
# #             "gpt": "assistant",
# #             "model": "assistant",
# #             "system": "system",
# #             "tool": "tool",
# #             "function": "tool",
# #         }
# #         return role_map.get(role, role)


# #     def _normalize_message_content(self, content: Any) -> str:
# #         if isinstance(content, str):
# #             return content
# #         if content is None:
# #             return ""
# #         if isinstance(content, list):
# #             flattened_content = []
# #             for item in content:
# #                 if isinstance(item, str):
# #                     flattened_content.append(item)
# #                 elif isinstance(item, dict):
# #                     item_text = item.get("text", item.get("content"))
# #                     if item_text is not None:
# #                         flattened_content.append(str(item_text))
# #             if flattened_content:
# #                 return "\n".join(flattened_content)
# #         return json.dumps(content, ensure_ascii=False)


# #     def _normalize_single_message(self, message: Any, default_role: str="user") -> Dict[str, str]:
# #         if isinstance(message, str):
# #             return {
# #                 "role": self._normalize_message_role(default_role),
# #                 "content": message,
# #             }

# #         if not isinstance(message, dict):
# #             return {
# #                 "role": self._normalize_message_role(default_role),
# #                 "content": self._normalize_message_content(message),
# #             }

# #         if "messages" in message:
# #             nested_messages = self._normalize_message_list(message["messages"])
# #             return nested_messages[0] if nested_messages else {
# #                 "role": self._normalize_message_role(default_role),
# #                 "content": "",
# #             }

# #         role = message.get("role", message.get("from", default_role))
# #         content = message.get("content", message.get("value", message.get("text", "")))
# #         return {
# #             "role": self._normalize_message_role(role),
# #             "content": self._normalize_message_content(content),
# #         }


# #     def _normalize_message_list(self, raw_messages: Any) -> List[Dict[str, str]]:
# #         if isinstance(raw_messages, str):
# #             return [self._normalize_single_message(raw_messages, default_role="user")]

# #         if isinstance(raw_messages, dict):
# #             if "messages" in raw_messages:
# #                 return self._normalize_message_list(raw_messages["messages"])
# #             return [self._normalize_single_message(raw_messages, default_role="user")]

# #         if isinstance(raw_messages, list):
# #             normalized_messages = []
# #             for message in raw_messages:
# #                 normalized_message = self._normalize_single_message(message, default_role="user")
# #                 if normalized_message["content"] != "":
# #                     normalized_messages.append(normalized_message)
# #             return normalized_messages

# #         return [self._normalize_single_message(raw_messages, default_role="user")]


# #     def _normalize_output_message(self, raw_output: Any) -> Optional[Dict[str, str]]:
# #         if raw_output is None:
# #             return None

# #         if isinstance(raw_output, list):
# #             normalized_messages = self._normalize_message_list(raw_output)
# #             if not normalized_messages:
# #                 return None
# #             final_message = normalized_messages[-1]
# #             final_message["role"] = "assistant"
# #             return final_message

# #         normalized_message = self._normalize_single_message(raw_output, default_role="assistant")
# #         normalized_message["role"] = "assistant"
# #         return normalized_message if normalized_message["content"] != "" else None


# #     def _convert_llama_nemotron_sft_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
# #         messages = self._normalize_message_list(example["input"])
# #         output_message = self._normalize_output_message(example["output"])

# #         if output_message is not None:
# #             if messages and messages[-1]["role"] == "assistant":
# #                 if messages[-1]["content"] != output_message["content"]:
# #                     messages[-1] = output_message
# #             else:
# #                 messages.append(output_message)

# #         return {
# #             "messages": messages,
# #         }
            
    
# #     def _check_hf_json_format(self, data_files: List[str]):
# #         for single_file in tqdm(data_files, desc='Checking dataset keys'):
# #             # get type and check if it is consistent
# #             json_data_type = get_dataset_type_fast(single_file)
# #             if not json_data_type:
# #                 raise ValueError(
# #                     f'"{KEY_TYPE}" must be provided to initialize a dataset,'
# #                     f' e.g.\n'
# #                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
# #                 )
# #             if self.type is None:
# #                 self.type = json_data_type
# #             elif self.type != json_data_type:
# #                 raise ValueError(
# #                     'All task files must have same data types. Previous'
# #                     f' files have type "{self.type}", but in file'
# #                     f' {single_file}, it has type "{self.type}".'
# #                 )
# #             # check if instances key is provided
# #             key_instances_exists_flag = check_dataset_instances_key_fast(single_file, KEY_INSTANCES)
# #             if not key_instances_exists_flag:
# #                 raise ValueError(
# #                     f'"{KEY_INSTANCES}" must be provided to initialize a'
# #                     f' dataset, e.g.\n'
# #                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
# #                 )


# #     def from_dict(self, dict_obj: dict, *args, **kwargs):
# #         r"""
# #         Create a Dataset object from a dictionary.

# #         Return a Dataset given a dict with format:
# #             {
# #                 "type": TYPE,
# #                 "instances": [
# #                     {
# #                         "key_1": VALUE_1.1,
# #                         "key_2": VALUE_1.2,
# #                         ...
# #                     },
# #                     {
# #                         "key_1": VALUE_2.1,
# #                         "key_2": VALUE_2.2,
# #                         ...
# #                     },
# #                     ...
# #                 ]
# #             }

# #         Parameters
# #         -----------

# #         dict_obj : dict.
# #             A dictionary containing the dataset information.
        
# #         args : Optional.
# #             Positional arguments.
        
# #         kwargs : Optional.
# #             Keyword arguments.

# #         Returns
# #         ---------

# #         self : Dataset object.
# #         """
# #         if self.backend == "huggingface":
# #             if KEY_TYPE not in dict_obj:
# #                 raise ValueError(
# #                     f'"{KEY_TYPE}" must be provided to initialize a dataset,'
# #                     f' e.g.\n'
# #                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
# #                 )
# #             if KEY_INSTANCES not in dict_obj:
# #                 raise ValueError(
# #                     f'"{KEY_INSTANCES}" must be provided to initialize a'
# #                     f' dataset, e.g.\n'
# #                     f'    {TEXT_ONLY_DATASET_DESCRIPTION}'
# #                 )

# #             self.type = dict_obj[KEY_TYPE]
# #             if not self.type in INSTANCE_FIELDS_MAP:
# #                 raise ValueError(f'type "{self.type}" is not supported')

# #             correct_fields = INSTANCE_FIELDS_MAP[self.type]

# #             for i, instance in enumerate(dict_obj[KEY_INSTANCES]):
# #                 fields = instance.keys()
# #                 if not set(correct_fields).issubset(set(fields)):
# #                     raise ValueError(
# #                         f'data instance fields incorrect'
# #                         f' {list(correct_fields)} are required.'
# #                     )

# #             try:
# #                 hf_dict = {}
# #                 if len(dict_obj[KEY_INSTANCES]) > 0:
# #                     for key in dict_obj[KEY_INSTANCES][0].keys():
# #                         hf_dict[key] = [
# #                             instance[key] for instance in dict_obj[KEY_INSTANCES]
# #                         ]

# #                 self.backend_dataset = HFDataset.from_dict(hf_dict, *args, **kwargs)
# #             except AttributeError as ex:
# #                 raise ValueError(
# #                     f"Error occurs: {ex}. Failed to convert dict to"
# #                     f" \"{self.type}\" dataset," f" the standard format is as"
# #                     f" follows:\n"
# #                     f"    {DATASET_DESCRIPTION_MAP[self.type]}"
# #                 )
# #             self._check_instance_format()

# #             return self
# #         elif self.backend == "dict":
# #             self.backend_dataset = dict_obj
# #             self.type = dict_obj[KEY_TYPE]
# #             return self
# #         else:
# #             raise NotImplementedError(
# #                 f'Currently .from_dict is not supported for backend "{self.backend}"'
# #             )


# #     @classmethod
# #     def create_from_dict(cls, dict_obj, *args, **kwargs):
# #         r"""
# #         Returns
# #         --------

# #         Returns a Dataset object given a dict.
# #         """
# #         empty_data_args = DatasetArguments(dataset_path=None)
# #         dataset = Dataset(empty_data_args)
# #         return dataset.from_dict(dict_obj)


# #     def to_dict(self):
# #         r"""
# #         Returns
# #         ---------

# #         Return a dict represents the dataset:
# #             {
# #                 "type": TYPE,
# #                 "instances": [
# #                     {
# #                         "key_1": VALUE_1.1,
# #                         "key_2": VALUE_1.2,
# #                         ...
# #                     },
# #                     {
# #                         "key_1": VALUE_2.1,
# #                         "key_2": VALUE_2.2,
# #                         ...
# #                     },
# #                     ...
# #                 ]
# #             }

# #         A python dict object represents the content of this dataset.
# #         """
# #         if self.backend == "huggingface":
# #             dict_obj = {}
# #             dict_obj[KEY_TYPE] = self.get_type()
# #             hf_dict = self.backend_dataset.to_dict()
# #             dict_obj[KEY_INSTANCES] = []

# #             first_key = None
# #             for key in hf_dict.keys():
# #                 first_key = key
# #                 break

# #             if first_key is not None:
# #                 num_instances = len(hf_dict[first_key])
# #                 dict_obj[KEY_INSTANCES] = [
# #                     {
# #                         key: hf_dict[key][i] for key in hf_dict.keys()
# #                     }
# #                     for i in range(num_instances)
# #                 ]

# #             return dict_obj
# #         elif self.backend == "dict":
# #             dict_obj = self.backend_dataset
# #             return dict_obj
# #         else:
# #             raise NotImplementedError(
# #                 f'Current .to_dict is not supported for backend "{self.backend}"'
# #             )


# #     def to_list(self):
# #         """Returns a list of instances."""
# #         if self.backend == "huggingface":
# #             instance_list = [self.backend_dataset.__getitem__(idx)
# #                              for idx in range(len(self.backend_dataset))]
# #             return instance_list
# #         elif self.backend == "dict":
# #             instance_list = copy.deepcopy(self.backend_dataset[KEY_INSTANCES])
# #             # TODO: should be a list of instances, instance should be huggingface datasets row format
# #             return instance_list
# #         else:
# #             raise NotImplementedError(
# #                 f'Current .to_list is not supported for backend "{self.backend}"'
# #             )


# #     def map(self, *args, **kwargs):
# #         r"""
# #         Parameters
# #         ------------
# #         args : Optional.
# #             Positional arguments.
        
# #         kwargs : Optional.
# #             Keyword arguments.

# #         Returns
# #         ---------

# #         self : Dataset object.
# #         """
# #         # If the dataset uses Hugging Face as the backend, 
# #         # call the `map()` function of the Hugging Face backend dataset
# #         if self.backend == "huggingface":
# #             # Set the mapped dataset as the backend dataset of the current dataset
# #             mapped_backend_dataset = self.backend_dataset.map(*args, **kwargs)
# #             self.backend_dataset = mapped_backend_dataset
# #             return self
# #         else:
# #             # If the backend is not Hugging Face, raise a NotImplementedError
# #             raise NotImplementedError(
# #                 f'Currently .map is not supported for backend "{self.backend}"'
# #             )


# #     def get_backend(self) -> Optional[str]:
# #         r"""
# #         Returns
# #         ---------

# #         self.backend
# #         """
# #         return self.backend


# #     def get_backend_dataset(self):
# #         r"""
# #         Returns
# #         ---------

# #         self.backend_dataset
# #         """
# #         return self.backend_dataset


# #     def get_fingerprint(self):
# #         r"""
# #         Returns
# #         ---------

# #         Fingerprint of the backend_dataset which controls the cache
# #         """
# #         return self.backend_dataset._fingerprint

    
# #     def get_data_args(self):
# #         r"""
# #         Returns
# #         ---------

# #         self.data_args
# #         """
# #         return self.data_args


# #     def get_type(self) -> str:
# #         r"""
# #         Returns
# #         ---------

# #         self.type
# #         """
# #         return self.type
    
    
# #     def save(
# #         self, 
# #         file_path: str, 
# #         format: str="json"
# #     ):
# #         r"""
# #         Save the dataset to a json file.

# #         Parameters
# #         ------------
# #         file_path : str.
# #             The path to the file where the dataset will be saved.
# #         """
# #         if format == "json":
# #             assert Path(file_path).suffix == ".json", "The file path must have a .json extension."
# #             with open(file_path, "w", encoding='utf-8') as fout:
# #                 json.dump(self.to_dict(), fout, indent=4, ensure_ascii=False)
                
# #         else:
# #             logger.error(f"Unsupported format when saving the dataset: {format}.")
        
            
# #     def sample(self, n: int, seed: int=42):
# #         r"""
# #         Sample n instances from the dataset.

# #         Parameters
# #         ------------
# #         n : int.
# #             The number of instances to sample from the dataset.

# #         Returns
# #         ---------

# #         sample_dataset : Dataset object.
# #             A new dataset object containing the sampled instances.
# #         """
# #         if self.backend == "huggingface":
# #             sampled_dataset = self.backend_dataset.shuffle(seed=seed).select(range(n))
# #             output_dataset = self.create_from_dict(
# #                 {
# #                     "type": self.get_type(),
# #                     "instances": [
# #                         {
# #                             col_name: sampled_dataset[col_name][i] for col_name in sampled_dataset.column_names
# #                         } for i in range(n)
# #                     ]
# #                 }
# #             )
# #             return output_dataset
# #         else:
# #             raise NotImplementedError(
# #                 f'Currently .sample is not supported for backend "{self.backend}"'
# #             )
            
            
# #     def train_test_split(self, test_size: float=0.2, shuffle: bool=True, seed: int=42):
# #         r"""
# #         Split the dataset into training and testing sets.

# #         Parameters
# #         ------------
# #         test_size : float, default=0.2.
# #             The proportion of the dataset that will be used for testing.

# #         Returns
# #         ---------

# #         train_dataset : Dataset object.
# #             A new dataset object containing the training instances.
        
# #         test_dataset : Dataset object.
# #             A new dataset object containing the testing instances.
# #         """
# #         if self.backend == "huggingface":
# #             splited = self.backend_dataset.train_test_split(
# #                 test_size=test_size, shuffle=shuffle, seed=seed
# #             )
# #             train_dataset = self.create_from_dict(
# #                 {
# #                     "type": self.get_type(),
# #                     "instances": [
# #                         {
# #                             col_name: splited["train"][col_name][i] for col_name in splited["train"].column_names
# #                         } for i in range(len(splited["train"]))
# #                     ]
# #                 }
# #             )
# #             test_dataset = self.create_from_dict(
# #                 {
# #                     "type": self.get_type(),
# #                     "instances": [
# #                         {
# #                             col_name: splited["test"][col_name][i] for col_name in splited["test"].column_names
# #                         } for i in range(len(splited["test"]))
# #                     ]
# #                 }
# #             )
# #             return train_dataset, test_dataset
# #         else:
# #             raise NotImplementedError(
# #                 f'Currently .train_test_split is not supported for backend "{self.backend}"'
# #             )
            
            
# #     def drop_instances(self, indices: list):
# #         r"""
# #         Drop instances from the dataset.

# #         Parameters
# #         ------------
# #         indices : list.
# #             A list of indices of the instances to drop from the dataset.
# #         """
# #         if self.backend == "huggingface":
# #             self.backend_dataset = self.backend_dataset.remove_indices(indices)
# #         else:
# #             raise NotImplementedError(
# #                 f'Currently .drop_instances is not supported for backend "{self.backend}"'
# #             )
            
    
# #     def sanity_check(
# #         self, 
# #         drop_invalid: bool=True,
# #     ):
# #         r"""
# #         Perform a sanity check on the dataset.
# #         """
# #         if self.backend == "huggingface":
# #             self.hf_dataset_sanity_check(drop_invalid)
# #         else:
# #             raise NotImplementedError(
# #                 f'Currently .sanity_check is not supported for backend "{self.backend}"'
# #             )
            
            
# #     def hf_dataset_sanity_check(
# #         self,
# #         drop_invalid: bool=True,
# #     ):
# #         r"""
# #         Perform a sanity check on the HuggingFace dataset.
# #         """
# #         if self.backend_dataset is None or len(self.backend_dataset) == 0:
# #             raise ValueError("Dataset is empty.")

# #         if self.type == 'text_to_textlist':
# #             num_output_per_instance = len(self.backend_dataset['output'][0])
# #             dataset_cache = self.backend_dataset.filter(lambda x: len(x['input'])!=0)
# #             dataset_cache = self.backend_dataset.filter(lambda x: len(x['output']) == num_output_per_instance)
# #             dataset_cache = self.backend_dataset.filter(lambda x: not all([len(output) == 0 for output in x['output']]))
            
# #             if len(dataset_cache) != len(self.backend_dataset):
# #                 warning_info = (
# #                     f"Found {len(self.backend_dataset) - len(dataset_cache)} invalid instances "
# #                     "during hf_dataset_sanity_check, please check:\n"
# #                     "   1. length of input strings should not be empty\n"
# #                     "   2. length of output strings should not be all empty\n"
# #                     "   3. number of output strings should be consistent\n" # since we will use tensor reshape later
# #                 )
# #                 if drop_invalid:
# #                     self.backend_dataset = dataset_cache
# #                     logger.warning(warning_info+"Invalid instances are dropped.")
# #                 else:
# #                     raise ValueError(warning_info)
        
# #         else:
# #             logger.warning(f"No sanity check for {self.type} dataset.")
