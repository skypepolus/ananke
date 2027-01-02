"""Installing model weights from the dashboard: what can be installed, and running tools/aot_install.py with progress.

`catalog()` lists the models the installer knows (with their license, size and what is installed). `InstallJob` runs
the installer as a program, so that cancelling it is a signal that lets it remove what it had half written, and reads
the JSON events it prints (`--progress-json`) into a state a terminal or a window can draw.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[1] / "aot_install.py"
NATIVE_MODELS = (
    "qwen3.8-27b", "qwen3.8-27b-512k-q4_k_m",
    "qwen3.8-27b-512k-kivi8-g128-q4_k_m",
    "granite-4.2-30b-512k-q4_k_m", "granite-4.2-30b-512k-kivi8-g128-q4_k_m",
    "muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-kivi8-g128-q4_k", "muse-glimmer-1.5-30b-w4a8-q4_k",
    "all-MiniLM-L6-v2",
)
PHASE_NAMES = {"metadata": "downloading metadata", "vocabulary": "converting the vocabulary",
               "weights": "streaming FP16 weights", "weights_q4_k": "streaming Q4_K weights",
               "weights_q4_k_m": "streaming Q4_K_M weights",
               "vision": "streaming the vision tower",
               "quantize": "making Q4_K_M", "finish": "finishing"}


class InstallError(Exception):
    pass


_module = []


def installer_module():
    """tools/aot_install.py as a module (only its tables and helpers are used here)."""
    if not _module:
        spec = importlib.util.spec_from_file_location("ananke_aot_install", INSTALLER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _module.append(module)
    return _module[0]


def _license_url(installer, license_id):
    return installer.LICENSE_URLS.get(license_id) or ""


def _muse_manifest_current(manifest, spec):
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(record, dict) and
        record.get("vision_sha256") == spec["vision_aot_sha256"] and
        record.get("tokenizer_sha256") == spec["tokenizer_sha256"]
    )


def _granite_runtime_available(root, name):
    profile = {
        "granite-4.2-30b": "granite-4.2/30b",
        "granite-4.2-30b-512k-q4_k_m": "granite-4.2/30b-512k",
        "granite-4.2-30b-512k-kivi8-g128-q4_k_m":
            "granite-4.2/30b-512k-kivi8-g128",
    }.get(name)
    if profile is None:
        return None
    tools = root / "bin" / profile
    backend = tools / "q4_k_m"
    needed = (
        tools / "granite_session_create",
        tools / "granite_input_frontend",
        tools / "granite_output_frontend",
        tools / "granite_shutdown",
        backend / "granite_backend",
        backend / "granite_kernels.metallib",
    )
    return all(path.is_file() and os.access(path, os.X_OK) for path in needed[:5]) and needed[5].is_file()


def catalog(moirae_root, moirai_root=None):
    """Every model the installer knows, as dictionaries, with what is installed under `moirae_root`."""
    installer = installer_module()
    root = Path(moirae_root)
    native_installer = (
        Path(moirai_root) / "bin" / "ananke-aot-install"
        if moirai_root is not None else None)
    native_ready = (
        native_installer is not None and native_installer.is_file() and
        os.access(native_installer, os.X_OK))
    result = []
    for kind, table in (("qwen35", installer.QWEN35_MODELS), ("gguf", installer.MUSE_MODELS),
                        ("sharded", installer.SHARDED_MODELS), ("small", installer.MODELS)):
        for name, spec in table.items():
            entry = {"name": name, "kind": kind, "repo_id": spec["repo_id"], "revision": spec["revision"],
                     "license": spec["license"], "license_url": _license_url(installer, spec["license"]),
                     "repo_url": "https://huggingface.co/" + spec["repo_id"], "installed": [], "sizes": {}}
            runtime_available = _granite_runtime_available(root, name)
            if runtime_available is not None:
                entry["runtime_available"] = runtime_available
            if kind == "qwen35":
                precisions = spec.get("precisions", installer.QWEN35_PRECISIONS)
                entry["precisions"] = list(precisions)
                entry["sizes"] = dict(spec["sizes"], download=spec["download_bytes"])
                family = root / "bin" / spec["family"]
                entry["installed"] = [p for p in precisions
                                      if (family / p / installer.QWEN35_WEIGHTS).is_file()]
                entry["quantizer"] = (
                    native_ready or installer.find_quantizer(root) is not None)
                if "runtime_family" in spec:
                    runtime = root / "bin" / spec["runtime_family"] / "q4_k_m"
                    entry["runtime_available"] = (
                        all((runtime / tool).is_file() and os.access(runtime / tool, os.X_OK)
                            for tool in ("qwen3_5_session_create", "qwen3_5_input_frontend",
                                         "qwen3_5_output_frontend", "qwen3_5_shutdown", "qwen3_5_backend"))
                        and (runtime / "qwen3_5_kernels.metallib").is_file())
            elif kind == "gguf":
                entry["precisions"] = list(spec["precisions"])
                entry["sizes"] = dict(spec["sizes"], download=spec["download_bytes"])
                family = root / "bin" / spec["family"]
                runtime = root / "bin" / spec.get("runtime_family", spec["family"]) / "q4_k"
                entry["runtime_available"] = (
                    all((runtime / tool).is_file() and os.access(runtime / tool, os.X_OK)
                        for tool in ("muse_session_create", "muse_input_frontend", "muse_output_frontend",
                                     "muse_shutdown", "muse_glimmer_backend"))
                    and (runtime / "muse_glimmer_kernels.metallib").is_file())
                model_dir = root / "models" / spec.get("asset_model", name)
                manifest = model_dir / "aot-manifest.json"
                assets = (
                    family / "q4_k" / spec["weights_file"],
                    family / spec["vision_file"],
                    family / spec["vocabulary_file"],
                    model_dir / spec["controls_file"],
                    model_dir / spec["tokenizer_file"],
                    manifest,
                )
                if all(path.is_file() for path in assets) and _muse_manifest_current(manifest, spec):
                    entry["installed"] = ["q4_k"]
                entry["text_assets_only"] = False
            else:
                entry["precisions"] = list(spec.get(
                    "precisions", ("fp16", "q8_0") if kind == "sharded" else ("fp32",)))
                if kind == "sharded":
                    if spec.get("output_dir"):
                        entry["sizes"] = dict(spec["sizes"], download=spec["download_bytes"])
                        entry["quantizer"] = (
                            (native_ready and name in NATIVE_MODELS) or
                            installer.find_quantizer(root) is not None)
                        entry["installed"] = [
                            p for p in entry["precisions"]
                            if (root / spec["output_dir"] / p /
                                spec["weights_file"]).is_file()
                        ]
                    else:
                        entry["installed"] = [p for p in entry["precisions"]
                                              if (root / "weights" /
                                                  (name + "-" + p + ".aot")).is_file()]
                manifest = root / "models" / name / "aot-manifest.json"
                if manifest.is_file() and not entry["installed"]:
                    try:
                        entry["installed"] = [json.loads(manifest.read_text(encoding="utf-8")).get("precision", "fp32")]
                    except (OSError, ValueError):
                        entry["installed"] = ["?"]
            result.append(entry)
    # Models that work with another one: what a Qwen model's managed conversations need to search their history.
    installed = {entry["name"] for entry in result if entry["installed"]}
    for entry in result:
        if entry["kind"] == "qwen35":
            entry["companions"] = [dict(companion) for companion in COMPANIONS["qwen35"]
                                   if companion["name"] not in installed]
    return result


COMPANIONS = {"qwen35": [{"name": "all-MiniLM-L6-v2", "why": "history search for managed conversations"}]}


def find(moirae_root, name):
    for entry in catalog(moirae_root):
        if entry["name"] == name:
            return entry
    raise InstallError("unknown model %s (see `models`)" % name)


def command(model, prefix, precisions, accept, quantizer=None, force=False, native_installer=None):
    """The installer's command line. `accept` must be the model's own license ID: nothing is accepted for the user."""
    installer = installer_module()
    table = {**installer.MODELS, **installer.SHARDED_MODELS, **installer.QWEN35_MODELS,
             **installer.MUSE_MODELS}
    if model not in table:
        raise InstallError("unknown model %s" % model)
    license_id = table[model]["license"]
    if accept != license_id:
        raise InstallError("the %s license of %s has not been accepted (it is %s)" % (
            license_id, table[model]["repo_id"], "not given" if not accept else "for %s" % accept))
    if native_installer is not None and model not in NATIVE_MODELS:
        raise InstallError(
            "the native installer supports only Qwen3.8, its 512K Q4 profile, "
            "the Granite 4.2 30B 512K Q4 profiles, Muse Glimmer 1.5, "
            "and MiniLM")
    if native_installer is not None and (
            not Path(native_installer).is_file() or not os.access(native_installer, os.X_OK)):
        raise InstallError("native installer is not installed: %s" % native_installer)
    launcher = [str(native_installer)] if native_installer is not None else [sys.executable, str(INSTALLER)]
    arguments = launcher + [model, "--prefix", str(prefix), "--accept-license", license_id, "--progress-json"]
    for precision in precisions or ():
        arguments += ["--precision", precision]
    if quantizer:
        arguments += ["--quantizer", str(quantizer)]
    if force:
        arguments.append("--force")
    return arguments


class InstallJob(threading.Thread):
    """One running install: start() it, read state() from anywhere, cancel() to stop it cleanly."""

    def __init__(self, arguments, environment=None):
        super().__init__(name="ananke-install", daemon=True)
        self.arguments = arguments
        self.environment = environment
        self.lock = threading.Lock()
        self.process = None
        self.phases, self.phase = [], ""
        self.message, self.label = "", ""
        self.current = self.total = 0
        self.error = ""
        self.finished = False
        self.cancelled = False
        self.started = time.monotonic()
        self.seconds = 0.0
        self.log = []

    def _handle(self, event):
        kind = event.get("event")
        with self.lock:
            if kind == "plan":
                self.phases = list(event.get("phases", []))
            elif kind == "phase":
                self.phase, self.message = event.get("phase", ""), event.get("message", "")
                self.current = self.total = 0
                self.label = ""
            elif kind == "progress":
                self.label = event.get("label", "")
                self.current, self.total = event.get("current", 0), event.get("total", 0)
            elif kind == "heartbeat":
                self.seconds = event.get("seconds", 0)
            elif kind == "error":
                self.error = event.get("message", "")
            elif kind == "done":
                self.finished = True

    def run(self):
        try:
            self.process = subprocess.Popen(self.arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                            env=self.environment, start_new_session=True)
        except OSError as error:
            with self.lock:
                self.error = "cannot start the installer: %s" % error
            return
        drain = threading.Thread(target=self._drain_errors, daemon=True)
        drain.start()
        for line in self.process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue    # a line of the converters' own output
            if isinstance(event, dict):
                self._handle(event)
        status = self.process.wait()
        drain.join(timeout=2)
        self.process.stdout.close()
        self.process.stderr.close()
        with self.lock:
            if status != 0 and not self.error and not self.cancelled:
                self.error = "the installer exited with status %d%s" % (status, ": " + self.log[-1] if self.log else "")
            self.finished = self.finished or (status == 0)

    def _drain_errors(self):
        for line in self.process.stderr:
            line = line.strip()
            if line:
                with self.lock:
                    self.log = (self.log + [line])[-20:]

    def cancel(self):
        """Asks the installer to stop; it removes the partly written files and exits."""
        with self.lock:
            self.cancelled = True
        process = self.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except OSError:
                pass

    def running(self):
        return self.is_alive()

    # Rough shares of an install's time, for one bar over all its phases.
    SHARE = {"metadata": 1, "vocabulary": 1, "weights": 70,
             "weights_q4_k": 70, "weights_q4_k_m": 70,
             "vision": 3, "quantize": 25}

    def state(self):
        with self.lock:
            step = self.phases.index(self.phase) + 1 if self.phase in self.phases else 0
            fraction = (self.current / self.total) if self.total else 0.0
            shares = [self.SHARE.get(phase, 1) for phase in self.phases]
            overall = 0.0
            if shares and step:
                overall = (sum(shares[:step - 1]) + shares[step - 1] * min(1.0, fraction)) / sum(shares)
            if self.finished:
                overall = 1.0
            return {"phase": self.phase, "phase_name": PHASE_NAMES.get(self.phase, self.phase), "step": step,
                    "steps": len(self.phases), "message": self.message, "label": self.label,
                    "current": self.current, "total": self.total, "fraction": min(1.0, fraction),
                    "overall": overall, "seconds": self.seconds, "elapsed": time.monotonic() - self.started,
                    "error": self.error, "finished": self.finished, "cancelled": self.cancelled,
                    "log": list(self.log)}


def preflight(moirae_root, model, precisions=None, force=False):
    """What this machine can take before `model` is installed into `moirae_root` (see aot_install.preflight): the free
    disk space against what the install writes, and the memory against what running each precision needs. `problems`
    stop an install; `warnings` do not."""
    installer = installer_module()
    table = {**installer.MODELS, **installer.SHARDED_MODELS, **installer.QWEN35_MODELS,
             **installer.MUSE_MODELS}
    if model not in table:
        raise InstallError("unknown model %s" % model)
    default = table[model].get("precisions", ("fp16",))[:1]
    return installer.preflight(model, precisions or default, Path(moirae_root), force)


def start(model, prefix, precisions, accept, quantizer=None, force=False, native_installer=None):
    """Starts the install, unless this machine cannot hold it (InstallError says why, before anything is downloaded)."""
    problems = preflight(prefix, model, precisions, force)["problems"]
    if problems:
        raise InstallError(problems[0])
    job = InstallJob(command(model, prefix, precisions, accept, quantizer, force, native_installer))
    job.start()
    return job


def describe(state):
    """A line for a state: "step 3/5 streaming FP16 weights: 41% (tensor 288/707 ...)"."""
    if state["error"]:
        return "failed: %s" % state["error"]
    if state["cancelled"]:
        return "cancelled"
    if state["finished"]:
        return "done"
    text = "%s (%d/%d)" % (state["phase_name"] or "starting", state["step"], state["steps"]) if state["steps"] else \
        (state["phase_name"] or "starting")
    if state["total"]:
        text += ": %d%%" % round(100 * state["fraction"])
        if state["label"]:
            text += " %s" % state["label"]
    elif state["phase"] == "quantize" and state["seconds"]:
        text += ": %d s" % state["seconds"]
    return text


def prefix_of(name, home=None):
    """The moirae tree of installation `name`."""
    from . import api
    return api._paths(name, home)["moirae"]
