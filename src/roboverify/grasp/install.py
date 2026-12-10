"""Prepare the Contact-GraspNet service used by the propose_grasps tool.

    roboverify-grasp-install /path/to/grasp-service

Creates in the target directory:
  contact_graspnet_pytorch/   PyTorch Contact-GraspNet at a fixed commit (with its released checkpoint)
  ora/resident.py, ora/LICENSE  ORA's GraspService adapter (Apache-2.0) at a fixed commit
  env/                        a virtualenv (inherits torch/numpy from the current interpreter) with extra packages
Set ROBOVERIFY_GRASP_DIR to the target directory afterwards. Requires git and a CUDA build of PyTorch.
"""
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

CGN_REPOSITORY = "https://github.com/uynitsuj/contact_graspnet_pytorch"
CGN_COMMIT = "da3dcfb2f53e43b186083ee4a9d1e232f73efc98"
CGN_ARTIFACTS = {
    "checkpoints/contact_graspnet/checkpoints/model.pt": "39fc3439d5814043ba64e0715c127c2e8aca6ea376c22614e11af1bc89317762",
    "checkpoints/contact_graspnet/config.yaml": "7ae6cc15c726e8ec2c46b0c799d58ca95caeb9ce9f261aaaf3e467712df76ac5",
}
ORA_RAW = "https://raw.githubusercontent.com/hao-ai-lab/ORA/4d7a26f7c52a18a9f1af292e967aa8b7a526ac61/"
ORA_FILES = {
    "resident.py": "fe255be4274996c15826765a68b62443adc62f3ece8f7b01fcd049131326e2ff",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
ORA_PATHS = {"resident.py": "ora/agent/model_services/resident.py", "LICENSE": "LICENSE"}
PACKAGES = ["trimesh==4.7.4", "pyrender==0.1.45", "fastapi==0.116.1", "uvicorn==0.35.0", "pyyaml"]


def run(args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, cwd=cwd)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    assert len(argv) == 1, "usage: roboverify-grasp-install /path/to/grasp-service"
    target = Path(argv[0]).resolve()
    target.mkdir(parents=True, exist_ok=True)

    source = target / "contact_graspnet_pytorch"
    if not source.exists():
        run(["git", "clone", "--filter=blob:none", "--no-checkout", CGN_REPOSITORY, source])
        run(["git", "-C", source, "sparse-checkout", "init", "--cone"])
        run(
            [
                "git",
                "-C",
                source,
                "sparse-checkout",
                "set",
                "contact_graspnet_pytorch",
                "Pointnet_Pointnet2_pytorch",
                "checkpoints/contact_graspnet",
            ]
        )
    run(["git", "-C", source, "checkout", "--detach", CGN_COMMIT])
    for name, digest in CGN_ARTIFACTS.items():
        assert sha(source / name) == digest, f"Unexpected Contact-GraspNet artifact: {name}"

    ora = target / "ora"
    ora.mkdir(exist_ok=True)
    for name, digest in ORA_FILES.items():
        path = ora / name
        if not path.exists():
            with urllib.request.urlopen(ORA_RAW + ORA_PATHS[name], timeout=120) as response:
                path.write_bytes(response.read())
        assert sha(path) == digest, f"Unexpected ORA file: {name}"

    env = target / "env"
    if not (env / "bin" / "python").exists():
        run([sys.executable, "-m", "venv", "--system-site-packages", env])
    run([env / "bin" / "python", "-m", "pip", "install", *PACKAGES])
    print(json.dumps(dict(prepared=str(target), contact_graspnet_commit=CGN_COMMIT)))


if __name__ == "__main__":
    main()
