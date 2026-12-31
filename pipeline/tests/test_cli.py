import os
import subprocess
import sys


def test_help_runs_without_hf_token():
    env = {key: value for key, value in os.environ.items() if key != "HF_TOKEN"}
    env["APP_ENV_FILE"] = ""

    result = subprocess.run(
        [sys.executable, "-m", "closet_pipeline", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "size-extraction" in result.stdout
