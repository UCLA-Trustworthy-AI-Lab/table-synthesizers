import io
import pickle
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

try:
    from stg.CLLM.cllm_synthesizer import CLLMSynthesizer, OPENAI_AVAILABLE
except ImportError:
    OPENAI_AVAILABLE = False


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------
@pytest.fixture
def cllm_model():
    """Pre-configured CLLMSynthesizer with test API key."""
    if not OPENAI_AVAILABLE:
        pytest.skip("openai not installed")
    return CLLMSynthesizer(api_key="test-key-12345", model="gpt-5-nano-2025-08-07")


@pytest.fixture
def trained_cllm(cllm_model, sample_data):
    """CLLMSynthesizer that has been fit on sample_data."""
    cllm_model.fit(sample_data)
    return cllm_model


def _make_csv_response(sample_data, n_rows=5):
    """Build a plausible CSV response mimicking LLM output."""
    rng = np.random.RandomState(42)
    rows = []
    for _ in range(n_rows):
        f1 = rng.randn()
        f2 = rng.randint(0, 10)
        t = rng.choice(["A", "B"])
        rows.append(f"{f1:.4f},{f2},{t}")
    return "\n".join(rows)


@pytest.fixture
def mock_openai_client():
    """Patch openai.OpenAI to return a mock client that produces CSV rows."""
    csv_text = _make_csv_response(None, n_rows=10)
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = csv_text

    with patch("stg.CLLM.cllm_synthesizer.openai.OpenAI") as mock_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_cls.return_value = mock_client
        yield mock_cls, mock_client


# ------------------------------------------------------------------
# Availability
# ------------------------------------------------------------------
def test_cllm_availability():
    assert isinstance(OPENAI_AVAILABLE, bool)


# ------------------------------------------------------------------
# Initialization
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_initialization():
    model = CLLMSynthesizer(api_key="test-key")
    assert model.api_key == "test-key"
    assert model.model_name == "gpt-5-nano-2025-08-07"
    assert model.temperature == 0.7
    assert model.max_tokens == 4096
    assert model.n_examples == 5
    assert model.batch_size_per_call == 10
    assert model.max_retries == 3
    assert model._table is None


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_custom_params():
    model = CLLMSynthesizer(
        api_key="k",
        model="gpt-4o",
        temperature=0.3,
        max_tokens=2048,
        n_examples=3,
        batch_size_per_call=5,
        max_retries=1,
    )
    assert model.model_name == "gpt-4o"
    assert model.temperature == 0.3
    assert model.max_tokens == 2048
    assert model.n_examples == 3
    assert model.batch_size_per_call == 5
    assert model.max_retries == 1


# ------------------------------------------------------------------
# Training / Fit
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_fit_stores_data(trained_cllm, sample_data):
    assert trained_cllm._table is not None
    assert list(trained_cllm._column_names) == list(sample_data.columns)
    assert len(trained_cllm._dtypes) == len(sample_data.columns)
    assert len(trained_cllm._column_stats) == len(sample_data.columns)
    assert trained_cllm._example_rows is not None
    assert len(trained_cllm._example_rows) <= trained_cllm.n_examples


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_rejects_dataloader():
    model = CLLMSynthesizer(api_key="test")
    tensor_data = torch.randn(100, 3)
    dataset = torch.utils.data.TensorDataset(tensor_data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32)
    with pytest.raises(ValueError, match="DataFrame"):
        model.fit(loader)


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_build_system_prompt(trained_cllm):
    prompt = trained_cllm._build_system_prompt()
    assert "synthetic" in prompt.lower()
    assert "CSV" in prompt


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_build_user_prompt(trained_cllm, sample_data):
    prompt = trained_cllm._build_user_prompt(5)
    # Should contain column names
    for col in sample_data.columns:
        assert col in prompt
    # Should contain example rows
    assert "example" in prompt.lower()
    # Should request 5 rows
    assert "5" in prompt


# ------------------------------------------------------------------
# Response parsing
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_parse_response_valid_csv(trained_cllm):
    csv_text = "0.5,3,A\n-1.2,7,B\n0.8,1,A"
    df = trained_cllm._parse_response(csv_text, 3)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == trained_cllm._column_names


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_parse_response_with_code_fences(trained_cllm):
    csv_text = "```csv\n0.5,3,A\n-1.2,7,B\n```"
    df = trained_cllm._parse_response(csv_text, 2)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_parse_response_malformed(trained_cllm):
    garbage = "Sorry, I cannot generate data for you."
    df = trained_cllm._parse_response(garbage, 5)
    assert list(df.columns) == trained_cllm._column_names and len(df) == 0


# The start of a real answer of Qwen3.5 with its thinking on.
THINKING = """Thinking Process:

1.  **Analyze the Request:**
    *   Output Format: Exactly 10 CSV rows (no header, no markdown, no extra text).
    *   `target`: Categorical, values=['A', 'B'].
    *   I need to vary them slightly, or keep it random, but not too much
    Draft:
    9.9,9,A
    9.8,9,B
    One last check: no header, no explanation, no markdown fences.
"""


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("answer, expected", [
    (THINKING + "</think>\n\n0.5,3,A\n-1.2,7,B", [[0.5, 3, "A"], [-1.2, 7, "B"]]),   # not the draft
    (THINKING, []),                                               # the token limit cut the answer
    ("Here are the rows:\n0.5,3,A\n-1.2,7,B", [[0.5, 3, "A"], [-1.2, 7, "B"]]),
    ("feature1,feature2,target\n0.5,3,A", [[0.5, 3, "A"]]),
    ("0.5, 3.0, 'B'\n0.5,3,\"A\"", [[0.5, 3, "A"]]),             # 'B' with its quotes is not a label
], ids=["after thinking", "only thinking", "a sentence", "a header", "quotes"])
def test_cllm_uses_only_lines_that_fit_the_columns(answer, expected, trained_cllm):
    df = trained_cllm._parse_response(answer, 10)
    assert df.values.tolist() == expected
    assert not expected or df.dtypes.astype(str).tolist()[:2] == ["float64", "int64"]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("line", ["0.5,3", "0.5,3,A,1", "0.5,x,A", ",3,A", "inf,3,A", "0.5,3,C", "0.5,3,"])
def test_cllm_leaves_out_a_line_that_does_not_fit(line, trained_cllm):
    df = trained_cllm._parse_response(f"0.1,1,B\n{line}\n0.2,2,A", 10)
    assert df.values.tolist() == [[0.1, 1, "B"], [0.2, 2, "A"]]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_reads_missing_values_flags_and_free_text(cllm_model):
    names = [f"name {i}" for i in range(30)]   # the prompt shows only 20 labels, so a new one is permitted
    cllm_model.fit(pd.DataFrame({"x": [1.5, None] * 15, "flag": [True, False] * 15, "name": names,
                                 "city": ["Rome", None] * 15}))
    df = cllm_model._parse_response('2.5,True,"Smith, J.",Rome\n,false,name 3,', 5)
    assert df["flag"].tolist() == [True, False] and df["name"].tolist() == ["Smith, J.", "name 3"]
    assert df["x"].isna().tolist() == [False, True] and df["city"].isna().tolist() == [False, True]


def _table(texts):
    return pd.DataFrame({"text": texts, "x": np.arange(len(texts)) + 0.5, "last": texts})


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("texts", [
    [" <=50K", " >50K"] * 15,                       # the Adult table has a space before each label
    ["A", "B "] * 15,
    ["a", " a"] * 15,                               # two labels that differ only in the space
    [f" country {i}" for i in range(30)],           # more labels than the prompt shows
    [f"a\nb{i}" for i in range(30)],
    [f'say ""{i}"", then\n\n1,2.5,"x"' for i in range(30)],
], ids=["space before", "space after", "space differs", "free text with a space", "line break", "quotes and lines"])
def test_cllm_reads_its_own_table_back(texts, cllm_model):
    table = _table(texts)
    cllm_model.fit(table)
    for answer in (table.to_csv(index=False, header=False), table.to_csv(index=False, lineterminator="\r\n")):
        pd.testing.assert_frame_equal(cllm_model._parse_response(answer, 30), table)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_adds_the_space_that_the_model_left_out(cllm_model):
    cllm_model.fit(_table([" <=50K", " >50K"] * 15))
    df = cllm_model._parse_response("<=50K,1,>50K\n>50K, 2,  <=50K", 5)
    assert df.values.tolist() == [[" <=50K", 1.0, " >50K"], [" >50K", 2.0, " <=50K"]]
    cllm_model.fit(_table([f" name {i}" for i in range(30)]))
    assert cllm_model._parse_response("new,1,name 3", 5).values.tolist() == [[" new", 1.0, " name 3"]]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("texts", [[f"a\nb{i}" for i in range(30)], [f"name {i}" for i in range(30)]],
                         ids=["with line breaks", "without line breaks"])
def test_cllm_does_not_use_a_piece_of_a_text(texts, cllm_model):
    cllm_model.fit(_table(texts))
    good = "p,1,q\nr,2,s\nt,3,u\n"
    df = cllm_model._parse_response(good + '"open,1,q\nb",2,z"\nv,4,"cut', 9)
    assert df["text"].tolist() == ["p", "r", "t"]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_drops_a_line_that_the_token_limit_cut(trained_cllm, mock_openai_client):
    choice = mock_openai_client[1].chat.completions.create.return_value.choices[0]
    choice.message.content, choice.finish_reason = "0.5,3,A\n12.75,1", "length"
    assert trained_cllm._call_api("system", "user") == "0.5,3,A"
    choice.message.content = None   # a server can put the thinking in another field
    assert trained_cllm._call_api("system", "user") == ""


# ------------------------------------------------------------------
# Generation (mocked API)
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_generate_mocked(trained_cllm, mock_openai_client):
    samples = trained_cllm._generate(5)
    assert isinstance(samples, pd.DataFrame)
    assert len(samples) == 5
    assert list(samples.columns) == trained_cllm._column_names


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_generate_batched(trained_cllm, mock_openai_client):
    # batch_size_per_call is 10, requesting 25 should make 3 calls
    trained_cllm.batch_size_per_call = 10
    samples = trained_cllm._generate(25)
    _, mock_client = mock_openai_client
    assert mock_client.chat.completions.create.call_count >= 2
    assert isinstance(samples, pd.DataFrame)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_sample_dataframe(trained_cllm, mock_openai_client):
    samples = trained_cllm.sample(5, return_dataframe=True)
    assert isinstance(samples, pd.DataFrame)
    assert len(samples) == 5


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_sample_tensor(trained_cllm, mock_openai_client):
    tensor_out = trained_cllm.sample(5, return_dataframe=False)
    assert isinstance(tensor_out, torch.Tensor)
    assert tensor_out.shape[0] == 5


# ------------------------------------------------------------------
# Checkpointing
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_get_state_excludes_api_key(trained_cllm):
    state = trained_cllm.get_state()
    assert "api_key" not in state
    # Verify useful data IS present
    assert "stored_data" not in state and "table" in state
    assert "column_names" in state
    assert "dtypes" in state
    assert "column_stats" in state


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_a_pickled_model_has_no_api_key(sample_data, monkeypatch, mock_openai_client):
    """Also the object that main.py and the README use."""
    from stg.tableSynthesizer import TableSynthesizer
    model = TableSynthesizer("CLLM", config={"api_key": "secret-key-1"})
    model.fit(sample_data)
    data = pickle.dumps(model)
    assert b"secret-key-1" not in data
    assert model.model.api_key == "secret-key-1"   # the save does not change the model

    loaded = pickle.loads(data).model
    monkeypatch.setenv("OPENAI_API_KEY", "key-of-the-environment")
    assert len(loaded.sample(5, return_dataframe=True)) == 5
    assert mock_openai_client[0].call_args.kwargs["api_key"] == "key-of-the-environment"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_an_old_pickle_loses_its_api_key(trained_cllm, caplog):
    loaded = CLLMSynthesizer.__new__(CLLMSynthesizer)
    loaded.__setstate__({**vars(trained_cllm), "api_key": "secret-key-1"})
    assert loaded.api_key is None
    warnings = [r.getMessage() for r in caplog.records if "API key" in r.getMessage()]
    assert len(warnings) == 1 and "secret-key-1" not in warnings[0]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_load_state(trained_cllm):
    state = trained_cllm.get_state()

    model2 = CLLMSynthesizer(api_key="new-key")
    model2.load_state(state)
    assert model2._column_names == trained_cllm._column_names
    assert model2._dtypes == trained_cllm._dtypes
    # api_key should NOT be overwritten from checkpoint
    assert model2.api_key == "new-key"


# ------------------------------------------------------------------
# Error handling
# ------------------------------------------------------------------
@pytest.fixture
def no_key_env(monkeypatch):
    """No OpenAI key in the environment, whatever the shell has."""
    for name in ("OPENAI_API_KEY", "OPENAI_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_no_api_key_raises(sample_data, no_key_env):
    model = CLLMSynthesizer(api_key=None)
    model.fit(sample_data)
    with pytest.raises(ValueError, match="API key"):
        model._call_api("system", "user")


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_generate_before_fit():
    model = CLLMSynthesizer(api_key="test")
    with pytest.raises(RuntimeError, match="trained"):
        model._generate(5)


# ------------------------------------------------------------------
# The key from the environment (#78). main.py refuses api_key in the config.
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_no_key_error_names_the_environment_variables(sample_data, no_key_env):
    model = CLLMSynthesizer(api_key=None)
    model.fit(sample_data)
    with pytest.raises(ValueError, match="OPENAI_API_KEY_FILE"):
        model._call_api("system", "user")


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_reads_the_key_from_openai_api_key(sample_data, no_key_env, mock_openai_client):
    no_key_env.setenv("OPENAI_API_KEY", "env-key")
    model = CLLMSynthesizer(api_key=None)
    model.fit(sample_data)
    model.sample(5, return_dataframe=True)
    mock_cls, _ = mock_openai_client
    assert mock_cls.call_args.kwargs["api_key"] == "env-key"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_reads_the_key_from_openai_api_key_file(sample_data, no_key_env, mock_openai_client, tmp_path):
    secret = tmp_path / "openai_key"
    secret.write_text("file-key\n")
    no_key_env.setenv("OPENAI_API_KEY_FILE", str(secret))
    model = CLLMSynthesizer(api_key=None)
    model.fit(sample_data)
    model.sample(5, return_dataframe=True)
    mock_cls, _ = mock_openai_client
    assert mock_cls.call_args.kwargs["api_key"] == "file-key"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_api_key_argument_wins_over_the_environment(sample_data, no_key_env, mock_openai_client):
    no_key_env.setenv("OPENAI_API_KEY", "env-key")
    model = CLLMSynthesizer(api_key="arg-key")
    model.fit(sample_data)
    model.sample(5, return_dataframe=True)
    mock_cls, _ = mock_openai_client
    assert mock_cls.call_args.kwargs["api_key"] == "arg-key"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_does_not_keep_the_environment_key(sample_data, no_key_env, mock_openai_client):
    no_key_env.setenv("OPENAI_API_KEY", "env-key")
    model = CLLMSynthesizer(api_key=None)
    model.fit(sample_data)
    model.sample(5, return_dataframe=True)
    assert model.api_key is None
    assert "env-key" not in repr(model.get_state())


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_factory_with_no_key_in_the_config(sample_data, no_key_env, mock_openai_client):
    """The path that main.py takes: the config has no api_key, the environment has the key."""
    from stg.tableSynthesizer import TableSynthesizer, DEFAULT_MODELS

    if "CLLM" not in DEFAULT_MODELS:
        pytest.skip("CLLM not registered in factory")
    no_key_env.setenv("OPENAI_API_KEY", "env-key")
    ts = TableSynthesizer("CLLM", config={})
    ts.fit(sample_data)
    samples = ts.sample(5, return_dataframe=True)
    assert samples.shape == (5, sample_data.shape[1])
    mock_cls, _ = mock_openai_client
    assert mock_cls.call_args.kwargs["api_key"] == "env-key"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_from_a_main_py_config_uses_the_default_openai_model(no_key_env):
    """main.py's config has "model": "CLLM". That is the synthesizer, not the OpenAI model (#78)."""
    from stg.tableSynthesizer import TableSynthesizer, DEFAULT_MODELS

    if "CLLM" not in DEFAULT_MODELS:
        pytest.skip("CLLM not registered in factory")
    ts = TableSynthesizer("CLLM", config={"model": "CLLM", "N": 7})
    assert ts.model.model_name == "gpt-5-nano-2025-08-07"


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_llm_model_selects_the_openai_model(no_key_env, sample_data, mock_openai_client):
    from stg.tableSynthesizer import TableSynthesizer, DEFAULT_MODELS

    if "CLLM" not in DEFAULT_MODELS:
        pytest.skip("CLLM not registered in factory")
    no_key_env.setenv("OPENAI_API_KEY", "env-key")
    ts = TableSynthesizer("CLLM", config={"model": "CLLM", "N": 7, "llm_model": "gpt-x"})
    ts.fit(sample_data)
    ts.sample(5, return_dataframe=True)
    _, mock_client = mock_openai_client
    assert mock_client.chat.completions.create.call_args.kwargs["model"] == "gpt-x"


# ------------------------------------------------------------------
# Failed API calls must fail the run (#82)
# ------------------------------------------------------------------
def _status_error(cls, status, message):
    # openai 3.x uses httpx2, and openai 1.x uses httpx. The base image has
    # only httpx2.
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr("stg.CLLM.cllm_synthesizer.time.sleep", lambda s: None)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_raises_when_every_retry_fails(trained_cllm, mock_openai_client, no_sleep):
    _, mock_client = mock_openai_client
    mock_client.chat.completions.create.side_effect = TimeoutError("read timed out")
    trained_cllm.max_retries = 2
    with pytest.raises(RuntimeError, match="after 2 attempts.*read timed out"):
        trained_cllm.sample(5, return_dataframe=True)
    assert mock_client.chat.completions.create.call_count == 2


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_raises_when_no_response_has_rows(trained_cllm, mock_openai_client, no_sleep):
    _, mock_client = mock_openai_client
    mock_client.chat.completions.create.return_value.choices[0].message.content = THINKING
    with pytest.raises(RuntimeError, match="no rows.*thinking"):
        trained_cllm.sample(5, return_dataframe=True)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_does_not_retry_an_authentication_error(trained_cllm, mock_openai_client, no_sleep):
    import openai
    _, mock_client = mock_openai_client
    mock_client.chat.completions.create.side_effect = _status_error(
        openai.AuthenticationError, 401, "Incorrect API key provided: sk-proj-abc123secretXYZ")
    with pytest.raises(RuntimeError, match="AuthenticationError") as info:
        trained_cllm.sample(5, return_dataframe=True)
    assert mock_client.chat.completions.create.call_count == 1
    assert "abc123secretXYZ" not in str(info.value)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_does_not_retry_a_model_that_does_not_exist(trained_cllm, mock_openai_client, no_sleep):
    import openai
    _, mock_client = mock_openai_client
    mock_client.chat.completions.create.side_effect = _status_error(
        openai.NotFoundError, 404, "The model `CLLM` does not exist")
    with pytest.raises(RuntimeError, match="does not exist"):
        trained_cllm.sample(5, return_dataframe=True)
    assert mock_client.chat.completions.create.call_count == 1


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_hides_a_key_in_a_retried_error(trained_cllm, mock_openai_client, no_sleep):
    _, mock_client = mock_openai_client
    mock_client.chat.completions.create.side_effect = ConnectionError("proxy refused sk-abc123secretXYZ")
    trained_cllm.max_retries = 1
    with pytest.raises(RuntimeError) as info:
        trained_cllm.sample(5, return_dataframe=True)
    assert "abc123secretXYZ" not in str(info.value)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_retry_after_one_failure_still_succeeds(trained_cllm, mock_openai_client, no_sleep):
    _, mock_client = mock_openai_client
    good = mock_client.chat.completions.create.return_value
    mock_client.chat.completions.create.side_effect = [TimeoutError("once"), good]
    samples = trained_cllm.sample(5, return_dataframe=True)
    assert len(samples) == 5


# ------------------------------------------------------------------
# Factory registration
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_factory(sample_data, mock_openai_client):
    from stg.tableSynthesizer import TableSynthesizer, DEFAULT_MODELS

    if "CLLM" not in DEFAULT_MODELS:
        pytest.skip("CLLM not registered in factory")

    ts = TableSynthesizer("CLLM", config={"api_key": "test-key"})
    ts.fit(sample_data)
    samples = ts.sample(5, return_dataframe=True)
    assert samples.shape == (5, sample_data.shape[1])


# ------------------------------------------------------------------
# Numeric-only data
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_numeric_only_data(mock_openai_client):
    np.random.seed(42)
    df = pd.DataFrame({
        "x": np.random.randn(50),
        "y": np.random.rand(50) * 10,
    })
    model = CLLMSynthesizer(api_key="test")
    model.fit(df)

    # Override mock to return numeric CSV
    _, mock_client = mock_openai_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "0.5,3.2\n-1.2,7.1\n0.8,1.5\n0.1,4.0\n-0.3,6.6"
    mock_client.chat.completions.create.return_value = mock_response

    samples = model._generate(5)
    assert isinstance(samples, pd.DataFrame)
    assert len(samples) == 5
    assert list(samples.columns) == ["x", "y"]


# ------------------------------------------------------------------
# Categorical handling in prompts
# ------------------------------------------------------------------
@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_categorical_in_prompt(trained_cllm):
    prompt = trained_cllm._build_user_prompt(3)
    # The categorical column "target" stats should mention possible values
    assert "categorical" in prompt.lower()
    # Should list A and B as possible values
    target_stats = trained_cllm._column_stats["target"]
    assert target_stats["type"] == "categorical"
    assert "A" in target_stats["unique_values"]
    assert "B" in target_stats["unique_values"]


# ------------------------------------------------------------------
# Local servers
# ------------------------------------------------------------------
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("options, expected", [({}, None), ({"extra_body": NO_THINKING}, NO_THINKING)])
def test_cllm_sends_the_extra_settings_to_the_server(options, expected, sample_data, mock_openai_client):
    model = CLLMSynthesizer(api_key="k", **options)
    model.fit(sample_data)
    loaded = CLLMSynthesizer(api_key="k")
    loaded.load_state(model.get_state())
    for m in (model, loaded):
        m.sample(5)
        assert mock_openai_client[1].chat.completions.create.call_args.kwargs["extra_body"] == expected


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_loads_a_state_without_extra_settings(trained_cllm):
    state = {k: v for k, v in trained_cllm.get_state().items() if k != "extra_body"}
    CLLMSynthesizer(api_key="k").load_state(state)


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_refuses_extra_settings_that_are_not_a_dictionary():
    with pytest.raises(ValueError, match="extra_body"):
        CLLMSynthesizer(api_key="k", extra_body="enable_thinking=false")


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
def test_cllm_reads_a_column_with_few_dates(cllm_model):
    table = pd.DataFrame({"day": pd.to_datetime(["2020-01-01", "2020-02-01"] * 5), "x": np.arange(10) + 0.5})
    cllm_model.fit(table)
    df = cllm_model._parse_response(table.to_csv(index=False, header=False), 10)
    assert pd.to_datetime(df["day"]).tolist() == table["day"].tolist()


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("texts, expected", [
    ([f"a\nb{i}" for i in range(30)], "new\ntext"),       # the prompt shows a line break as \n
    ([f"C:\\new{i}" for i in range(30)], "new\\ntext"),   # a table that has a real backslash
])
def test_cllm_reads_a_line_break_that_the_model_wrote_as_two_characters(texts, expected, cllm_model):
    cllm_model.fit(_table(texts))
    assert cllm_model._parse_response('"new\\ntext",1,"new\\ntext"', 5)["text"].tolist() == [expected]


@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="openai not installed")
@pytest.mark.parametrize("labels, answer, expected", [
    (["None", "Mild"], "1, None, 2", "None"),
    ([" None", " Mild"], "1,None,2", " None"),
    (["None", "Mild", None], "1, None, 2", "None"),
    (["Severe", "Mild", None], "1, None, 2", None),
])
def test_cllm_keeps_a_label_that_looks_like_a_missing_value(labels, answer, expected, cllm_model):
    n = 10 * len(labels)
    cllm_model.fit(pd.DataFrame({"a": np.arange(n) + 0.5, "pain": labels * 10, "b": np.arange(n) + 0.5}))
    assert cllm_model._parse_response(answer, 5)["pain"].tolist() == [expected]
