import re

from ttransfer import PROJECT_ROOT
from ttransfer.prompts import list_templates

README = PROJECT_ROOT / "README.md"
SBATCH = PROJECT_ROOT / "scripts" / "deltaai_nli.sbatch"
ROW = re.compile(r"^\|\s*`([\w.\-]+\.txt)`\s*\|\s*`([0-9a-f]{64})`\s*\|\s*$", re.M)


def test_readme_prompt_hashes_match_prompt_files():
    listed = dict(ROW.findall(README.read_text(encoding="utf-8")))
    actual = {f"{t.name}.txt": t.sha256 for t in list_templates()}
    assert actual, "no prompt files found"
    assert listed == actual, "README prompt hash table is out of date; run `python -m ttransfer prompts`"


def test_sbatch_uses_placeholders_and_no_credentials():
    text = SBATCH.read_text(encoding="utf-8")
    for directive in ("--account", "--partition", "--time", "--mem", "--cpus-per-task"):
        assert re.search(rf"^#SBATCH {directive}=REPLACE_ME_", text, re.M), directive
    assert re.search(r"^#SBATCH --gpus-per-node=1$", text, re.M)
    assert "unset OPENAI_API_KEY" in text
    assert "HF_HUB_OFFLINE=1" in text and "TRANSFORMERS_OFFLINE=1" in text
    assert "--nli-revision" in text
    assert '--profile "${PROFILE}"' in text and "data/${PROFILE}" in text
    assert not re.search(r"sk-[A-Za-z0-9]", text)
