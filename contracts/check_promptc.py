"""Exercise real Composit failures in a disposable copy of the committed project."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "src/composit/nn/chain_rule.py"
PROBE = "undocumented_gradient_probe"


def check(folder):
    def report(*args, status=0):
        result = subprocess.run(["promptc", *args, "--json"], cwd=folder,
                                capture_output=True, text=True, timeout=300)
        if result.returncode != status:
            raise AssertionError((args, result.returncode, result.stderr, result.stdout[-1500:]))
        return json.loads(result.stdout)

    def missing_probe():
        rows = report("coverage", "--semantic")["diagnostics"]
        return any(row["source"] == SOURCE and row["code"] == "missing-parameter"
                   and PROBE in row["message"] for row in rows)

    shared = folder / "specs/gradients.section.prompt"
    original = shared.read_bytes()
    shared.write_bytes(original.replace(b"Sum contributions", b"Sum all contributions"))
    rows = report("drift", "--since", "HEAD")["diagnostics"]
    affected = {row["source"] for row in rows if row["code"] == "shared-changed"}
    assert {SOURCE, "contracts/adapter.py"} <= affected, affected
    shared.write_bytes(original + b"  Invariant: gradient_order\n    Duplicate.\n")
    assert "duplicate" in report("coverage", "--semantic", status=1)["error"]
    shared.write_bytes(original)

    source = folder / SOURCE
    clean = source.read_bytes()
    broken = clean.replace(b"input_vars_to_differentiate):",
                           f"input_vars_to_differentiate, {PROBE}=None):".encode(), 1)
    source.write_bytes(broken.replace(b"outgoing_gradient +=", b"outgoing_gradient -=", 1))
    assert missing_probe(), "New gradient parameter was not detected"
    rows = report("drift", "--since", "HEAD", status=1)["diagnostics"]
    codes = {row["code"] for row in rows if row["source"] == SOURCE}
    assert {"signature-changed", "unreviewed-source", "calculation-changed"} <= codes, codes
    cases = report("examples", "--all", status=1)["examples"]
    failure, = [row for row in cases if row["status"] == "failed" and row["name"] == "shared_gradient"]
    assert failure["failures"][0].get("field") == "dx", failure
    print("Detected the intentional gradient mismatch:", failure["failures"])

    source.write_bytes(clean)
    assert not missing_probe()
    assert not report("drift", "--since", "HEAD")["diagnostics"]
    cases = report("examples", "--all")["examples"]
    passed = {row["name"] for row in cases if row["status"] == "passed"}
    assert {"matmul_gradients", "shared_gradient"} <= passed, passed
    print("Restored the checkout and verified both gradients.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--quiet", "--local", "--no-hardlinks", ROOT, tmp], check=True)
        check(Path(tmp))
