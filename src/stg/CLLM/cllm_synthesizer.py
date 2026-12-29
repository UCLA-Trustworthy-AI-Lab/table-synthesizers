from __future__ import annotations

import io
import json
import logging
import math
import re
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..table_facts import TableFacts
from ..storage import env_secret

try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)

# Errors that a retry cannot fix: a bad key, no access, a bad model name, a bad request (#82).
_NO_RETRY = tuple(getattr(openai, name) for name in (
    "AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError")
    if OPENAI_AVAILABLE and hasattr(openai, name))
_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_*\-]+")


def _hide_keys(text: str) -> str:
    """Replace each OpenAI-style key in text, so a log or an error never shows a key."""
    return _KEY_PATTERN.sub("sk-[hidden]", text)


# One CSV field and the comma or the end after it: a text in quotes, or a text with no quotes.
_CSV_FIELD = re.compile(r'\s*"((?:[^"]|"")*)"\s*(,|\Z)|([^",]*)(,|\Z)')


def _split_record(record: str) -> list:
    """The fields of one CSV record, with their spaces. No fields, if a quote is not in its place.

    The csv module accepts such a quote, so it would read a piece of a text as a row.
    """
    fields, position = [], 0
    while True:
        match = _CSV_FIELD.match(record, position)
        if match is None:
            return []
        quoted, end, plain, plain_end = match.groups()
        fields.append(plain if quoted is None else quoted.replace('""', '"'))
        if not (end or plain_end):
            return fields
        position = match.end()


class CLLMSynthesizer(BaseSynthesizer):
    """
    LLM-based tabular data synthesizer using the OpenAI API.

    Uses few-shot prompting to generate synthetic tabular rows. The LLM is
    given column metadata and example rows from the training data, then asked
    to produce new rows in CSV format.

    For a local server with the same API, such as vLLM, set the environment variable
    OPENAI_BASE_URL and give the model name as llm_model. If the model writes its thinking
    into the answer, turn that off with extra_body (see the README).

    Based on the CLLM framework (https://github.com/seedatnabeel/CLLM).
    """

    extra_body = None   # also for a model that was pickled before this option was available

    def __init__(
        self,
        data_info=None,
        api_key: Optional[str] = None,
        model: str = "gpt-5-nano-2025-08-07",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        n_examples: int = 5,
        batch_size_per_call: int = 10,
        max_retries: int = 3,
        random_state: Optional[int] = None,
        llm_model: Optional[str] = None,
        extra_body: Optional[dict] = None,
        **kwargs,
    ):
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "CLLMSynthesizer requires the openai package. "
                "Install with: pip install openai"
            )

        if extra_body is not None and not isinstance(extra_body, dict):
            raise ValueError(f"extra_body must be a dictionary, not {type(extra_body).__name__}")

        super().__init__(data_info=data_info, **kwargs)
        self.api_key = api_key
        # A run config uses "model" for the synthesizer name, so it selects the OpenAI model with llm_model.
        self.model_name = llm_model or model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n_examples = n_examples
        self.batch_size_per_call = batch_size_per_call
        self.max_retries = max_retries
        self.random_state = random_state
        # More settings for the server, for example to turn off the thinking text of a local model.
        self.extra_body = extra_body

        self._table: Optional[TableFacts] = None
        self._column_names: List[str] = []
        self._dtypes: Dict[str, str] = {}
        self._column_stats: Dict[str, dict] = {}
        self._example_rows: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Training (stores data + metadata, no model fitting)
    # ------------------------------------------------------------------
    def fit(self, data):
        self.train(data)

    def train(self, train_data, batch_size=32):
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError(
                "CLLMSynthesizer only supports DataFrame input, not DataLoader"
            )

        self.start_threading()

        self._forget_table(train_data)
        self._column_names = list(train_data.columns)
        self._dtypes = {col: str(train_data[col].dtype) for col in train_data.columns}

        # Compute summary statistics per column
        self._column_stats = {}
        for col in train_data.columns:
            stats: dict = {}
            if pd.api.types.is_numeric_dtype(train_data[col]):
                stats["type"] = "numerical"
                stats["min"] = float(train_data[col].min())
                stats["max"] = float(train_data[col].max())
                stats["mean"] = float(train_data[col].mean())
                stats["std"] = float(train_data[col].std())
            else:
                stats["type"] = "categorical"
                vc = train_data[col].value_counts()
                stats["unique_values"] = vc.index.tolist()[:20]  # cap at 20
                stats["n_unique"] = int(train_data[col].nunique())
                stats["line_breaks"] = max((str(label).count("\n") for label in vc.index), default=0)
            stats["missing"] = bool(train_data[col].isna().any())
            self._column_stats[col] = stats

        # Select few-shot example rows
        rng = np.random.RandomState(self.random_state)
        n_ex = min(self.n_examples, len(train_data))
        idx = rng.choice(len(train_data), size=n_ex, replace=False)
        self._example_rows = train_data.iloc[idx].reset_index(drop=True)

        self.stop_threading()

    def _forget_table(self, table):
        self._table = TableFacts(table)

    def _rows_in_saved_model(self):
        if self._example_rows is not None and len(self._example_rows):
            return f"{len(self._example_rows)} real training rows, because the prompt shows them as examples"

    def _train(self, train_data):
        pass

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    def _build_system_prompt(self) -> str:
        return (
            "You are a synthetic tabular data generator. Your task is to generate "
            "realistic rows of tabular data that mirror the statistical properties, "
            "correlations, and patterns of the training data provided. Output ONLY "
            "valid CSV rows (no header, no explanation, no markdown fences). Each "
            "row must have exactly the same number of fields as columns specified."
        )

    def _build_user_prompt(self, n_rows: int) -> str:
        lines = []
        lines.append(f"Generate exactly {n_rows} new CSV rows for a table with these columns:\n")

        # Column schema
        for col in self._column_names:
            stats = self._column_stats[col]
            if stats["type"] == "numerical":
                lines.append(
                    f"- {col} (numerical): min={stats['min']:.4g}, "
                    f"max={stats['max']:.4g}, mean={stats['mean']:.4g}, "
                    f"std={stats['std']:.4g}"
                )
            else:
                vals = stats["unique_values"]
                lines.append(
                    f"- {col} (categorical): possible values = {vals}"
                )

        # Few-shot examples
        lines.append(f"\nHere are {len(self._example_rows)} example rows (CSV with header):")
        csv_buf = io.StringIO()
        self._example_rows.to_csv(csv_buf, index=False)
        lines.append(csv_buf.getvalue().strip())

        lines.append(
            f"\nGenerate exactly {n_rows} new rows in CSV format "
            f"(no header, no numbering, no extra text). "
            f"Each row must have exactly {len(self._column_names)} comma-separated fields."
        )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # API interaction
    # ------------------------------------------------------------------
    def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        # Read the environment at call time, so the key is never kept on the model (#78).
        api_key = self.api_key or env_secret("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "API key is required for generation. Set OPENAI_API_KEY, or set "
                "OPENAI_API_KEY_FILE to a secret file, or pass api_key in the constructor."
            )

        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body=self.extra_body,
        )
        text = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            text = text.rpartition("\n")[0]   # the token limit can cut the last line in a number
        return text

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------
    def _read_label(self, stats: dict, text: str) -> str:
        """The label for a text. A model can leave out or add spaces at the ends. KeyError: not a label."""
        labels = [str(label) for label in stats["unique_values"]]
        if stats.get("line_breaks") and not any("\\n" in label for label in labels):
            text = text.replace("\\n", "\n")   # the prompt shows a line break as these two characters
        if text in labels:
            return text
        same = [label for label in labels if label.strip() == text.strip()]
        if len(same) == 1:
            return same[0]
        # The prompt shows up to 20 labels. If it shows them all, a new label is an error.
        # A date is different: the example rows can show it in a shorter form than the list of labels.
        if stats["n_unique"] <= len(labels) and all(isinstance(x, (str, int)) for x in stats["unique_values"]):
            raise KeyError(text)
        space = " " if labels and all(label.startswith(" ") for label in labels) else ""
        return space + text.strip()

    def _read_field(self, col: str, text: str):
        """The value of one field. ValueError: no number or flag. KeyError: not a label of the column."""
        stats = self._column_stats[col]
        labels = {str(label).strip() for label in stats.get("unique_values", ())}
        if text.strip().lower() in ("", "nan", "none", "null") and text.strip() not in labels:
            if stats.get("missing", True):
                return None
            raise ValueError(f"{col} has no missing values")
        if stats["type"] == "categorical":
            return self._read_label(stats, text)
        text = text.strip()
        if self._dtypes[col].startswith("bool"):
            if text.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{text} is not a flag")
            return text.lower() in ("true", "1")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"{text} is not a number")
        return value if "float" in self._dtypes[col].lower() else round(value)

    def _records(self, text: str):
        """The lines of the answer. Lines are together if a text in quotes has a line break, as in the table."""
        line_breaks = sum(stats.get("line_breaks", 0) for stats in self._column_stats.values())
        lines = text.replace("\r\n", "\n").split("\n")
        i = 0
        while i < len(lines):
            n = 1
            if lines[i].count('"') % 2:   # a quote is open
                for k in range(2, line_breaks + 2):
                    if "\n".join(lines[i:i + k]).count('"') % 2 == 0:
                        n = min(k, len(lines) - i)
                        break
            record = "\n".join(lines[i:i + n])
            i += n
            if record.strip() and not record.strip().startswith("```"):
                yield record

    def _parse_response(self, response_text: str, n_expected: int) -> pd.DataFrame:
        """The lines of the answer that fit the columns. No rows, if most of the answer is not a table."""
        text = response_text.rpartition("</think>")[2]   # a model can write drafts of rows in its thinking
        rows, other_lines = [], 0
        for record in self._records(text):
            fields = _split_record(record)
            if [field.strip() for field in fields] == [str(col) for col in self._column_names]:
                continue   # a header
            try:
                if len(fields) != len(self._column_names):
                    raise ValueError("wrong number of fields")
                rows.append([self._read_field(col, field) for col, field in zip(self._column_names, fields)])
            except KeyError:
                pass
            except ValueError:
                other_lines += 1
        if other_lines > len(rows):
            logger.warning("CLLM: most lines of the answer are not rows of the table, so the answer is not used")
            rows = []

        df = pd.DataFrame(rows, columns=self._column_names, dtype=object)
        for col in self._column_names:
            if self._column_stats[col]["type"] == "categorical":
                continue
            missing = df[col].isna().any()
            if self._dtypes[col].startswith("bool"):
                df[col] = df[col].astype("boolean" if missing else bool)
            elif "float" in self._dtypes[col].lower():
                df[col] = df[col].astype(float)
            else:
                df[col] = df[col].astype("Int64" if missing else "int64")
        return df.head(n_expected)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate(self, n_samples: int, condition=None) -> pd.DataFrame:
        if self._table is None:
            raise RuntimeError("Model must be trained before generating samples")

        system_prompt = self._build_system_prompt()
        all_dfs = []
        remaining = n_samples

        while remaining > 0:
            batch_n = min(remaining, self.batch_size_per_call)
            user_prompt = self._build_user_prompt(batch_n)

            parsed_df = pd.DataFrame(columns=self._column_names)
            last_error = ("the responses had no rows that match the columns. If the model writes its thinking into "
                          "the answer, turn the thinking off or use a larger max_tokens")
            for attempt in range(self.max_retries):
                try:
                    response_text = self._call_api(system_prompt, user_prompt)
                    parsed_df = self._parse_response(response_text, batch_n)
                    if len(parsed_df) > 0:
                        break
                except _NO_RETRY as e:
                    raise RuntimeError(
                        f"CLLM: the OpenAI API refused the call ({type(e).__name__}): "
                        f"{_hide_keys(str(e))}") from None
                except Exception as e:
                    last_error = f"{type(e).__name__}: {_hide_keys(str(e))}"
                    logger.warning(
                        "API call attempt %d/%d failed: %s",
                        attempt + 1,
                        self.max_retries,
                        last_error,
                    )
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

            if len(parsed_df) == 0:
                # Do not return fewer rows than requested without an error (#82).
                raise RuntimeError(
                    f"CLLM: could not generate a batch of {batch_n} rows after "
                    f"{self.max_retries} attempts. Last error: {last_error}")
            all_dfs.append(parsed_df)
            remaining -= len(parsed_df)

        if all_dfs:
            result = pd.concat(all_dfs, ignore_index=True).head(n_samples)
        else:
            result = pd.DataFrame(columns=self._column_names)

        # Apply condition if provided
        if condition and isinstance(condition, dict):
            for col, val in condition.items():
                if col in result.columns:
                    result[col] = val

        return result

    def _encode_for_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        encoded_df = df.copy()
        for col in encoded_df.columns:
            if not pd.api.types.is_numeric_dtype(encoded_df[col]):
                encoded_df[col] = self._table.codes(encoded_df[col], col)
        return encoded_df

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            n = self._table.n_rows if self._table is not None else 100

        synthetic_df = self._generate(int(n))
        if return_dataframe:
            return synthetic_df

        encoded_df = self._encode_for_tensor(synthetic_df)
        return torch.tensor(
            encoded_df.to_numpy(dtype=float, copy=False), dtype=torch.float32
        )

    def generate(self, n_samples, condition=None):
        synthetic_df = self._generate(int(n_samples), condition=condition)
        synthetic_encoded_df = self._encode_for_tensor(synthetic_df)
        self._last_generated_df = synthetic_df
        return torch.tensor(
            synthetic_encoded_df.to_numpy(dtype=float, copy=False),
            dtype=torch.float32,
        )

    def decode_samples(self, tensor_samples):
        if (
            hasattr(self, "_last_generated_df")
            and self._last_generated_df is not None
            and self._last_generated_df.shape[0] == tensor_samples.shape[0]
        ):
            return self._last_generated_df

        if self._table is not None:
            return pd.DataFrame(tensor_samples.numpy(), columns=self._column_names)
        return pd.DataFrame(tensor_samples.numpy())

    # ------------------------------------------------------------------
    # Editing / Finetuning
    # ------------------------------------------------------------------
    def edit(self, x_row_df, intervention: dict, meta=None, n_samples=1):
        condition: Dict[str, object] = {}
        if isinstance(x_row_df, pd.DataFrame) and not x_row_df.empty:
            row = x_row_df.iloc[0]
            for col in x_row_df.columns:
                value = row[col]
                if pd.notna(value):
                    condition[col] = value

        if intervention:
            condition.update(intervention)

        return self._generate(n_samples=int(n_samples), condition=condition)

    def finetune(self, df_adapt, meta=None):
        self.train(df_adapt)
        return self

    def tta(self, df_adapt, meta=None):
        return self

    # ------------------------------------------------------------------
    # Checkpointing (never serialize api_key)
    # ------------------------------------------------------------------
    _NOT_SAVED = (*BaseSynthesizer._NOT_SAVED, "api_key")

    def __setstate__(self, state):
        super().__setstate__(state)
        self.api_key = None   # a loaded model reads OPENAI_API_KEY
        if state.get("api_key"):
            logger.warning("This CLLM file is from an earlier version, and it contains the API key. Do not share the "
                           "file. If another person has it, make a new key. Save the model again, and delete the old "
                           "file. The loaded model does not use this key: set OPENAI_API_KEY, or set api_key.")

    def get_state(self):
        self._warn_saved_rows()
        return {
            "table": self._table,
            "column_names": self._column_names,
            "dtypes": self._dtypes,
            "column_stats": self._column_stats,
            "example_rows": self._example_rows,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "n_examples": self.n_examples,
            "batch_size_per_call": self.batch_size_per_call,
            "max_retries": self.max_retries,
            "extra_body": self.extra_body,
        }

    def load_state(self, checkpoint):
        if checkpoint.get("stored_data") is not None:
            self._warn_old_file()
            self._forget_table(checkpoint["stored_data"])
        else:
            self._table = checkpoint.get("table")
        self._column_names = checkpoint["column_names"]
        self._dtypes = checkpoint["dtypes"]
        self._column_stats = checkpoint["column_stats"]
        self._example_rows = checkpoint["example_rows"]
        self.model_name = checkpoint.get("model_name", self.model_name)
        self.temperature = checkpoint.get("temperature", self.temperature)
        self.max_tokens = checkpoint.get("max_tokens", self.max_tokens)
        self.n_examples = checkpoint.get("n_examples", self.n_examples)
        self.batch_size_per_call = checkpoint.get("batch_size_per_call", self.batch_size_per_call)
        self.max_retries = checkpoint.get("max_retries", self.max_retries)
        self.extra_body = checkpoint.get("extra_body", self.extra_body)
