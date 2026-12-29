import pytest

from app.hub import validate_repo_id


@pytest.mark.parametrize(
    "repo_id",
    [
        "gpt2",
        "gpt_2",
        "123",
        "my-model",
        "my.model",
        "my_model-1.v2",
        "namespace/model",
        "org_1/model-2.v3",
        "a" * 96,
        "a" * 96 + "/model",
    ],
)
def test_validate_repo_id_accepts_canonical_ids(repo_id):
    assert validate_repo_id(repo_id) == repo_id


@pytest.mark.parametrize(
    "repo_id",
    [
        "",
        " ",
        " gpt2",
        "gpt2 ",
        "gpt 2",
        "org/model/extra",
        "/model",
        "org/",
        "my--model",
        "my..model",
        "gpt2.git",
        "org/model.git",
        "a" * 97,
        "a" * 97 + "/model",
        "-model",
        "model-",
        ".model",
        "model.",
        "-org/model",
        "org-/model",
        ".org/model",
        "org./model",
        "org/-model",
        "org/model-",
        "org/.model",
        "org/model.",
    ],
)
def test_validate_repo_id_rejects_invalid_ids(repo_id):
    with pytest.raises(ValueError):
        validate_repo_id(repo_id)
