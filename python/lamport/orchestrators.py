"""Export a prefill/decode deployment record to the orchestrators that run mixed pools (#235).

Lamport doesn't run traffic (decision 0015). ``lamport export`` turns a ``deployment-v2``
record into the files an orchestrator deploys:

- **NVIDIA Dynamo** (``--to dynamo``): one ``DynamoGraphDeployment`` with a frontend and the
  prefill and decode workers, after Dynamo's vLLM disaggregated example (:data:`DYNAMO`).
- **llm-d** (``--to llm-d``): a ``DisaggregatedSet`` for the two roles and the router's Helm
  values with the P/D scheduling profiles, after llm-d's P/D guide (:data:`LLM_D`).

Each role with a vLLM launch in the record (``lamport pd --engine vllm``) becomes workers that
run exactly those engine arguments: ``replicas`` pods of ``devices_per_replica`` accelerators.
A role without one is **plan-only**: Lamport doesn't know what runs its machine. Its workers get
the plan's replica count and accelerators, an image placeholder and no command, and are
annotated, so the operator supplies the worker.

Refused, with the reason: colocated records (that is one ``lamport serve``), launches the engine
can't realise, instances spanning more than one node, and records whose KV format changes
between the roles (vLLM's NIXL connector ships the KV as it is).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from lamport import machine, serving

# The upstream files each export follows, pinned.
DYNAMO = {
    "version": "v1.8.0",
    "source": "https://github.com/ai-dynamo/dynamo/blob/v1.8.0/examples/backends/vllm/deploy/"
    "disagg.yaml",
}
LLM_D = {
    "version": "v1.1.0",
    "source": "https://github.com/llm-d/llm-d/tree/v1.1.0/guides/pd-disaggregation",
}
PLAN_ONLY = "lamport.inferphysics.dev/plan-only"
_ROLES = ("prefill", "decode")
_DROP_ENV = {"VLLM_NIXL_SIDE_CHANNEL_PORT"}  # per-host offsets; each pod has its own address
# The launch's note that plain vLLM needs a proxy in front: the orchestrator is that router.
_ROUTED = "KV moves from prefill to decode over NIXL"


class ExportError(ValueError):
    """The record can't be exported to that orchestrator, and why."""


@dataclass
class Options:
    """What the record doesn't say about the cluster."""

    model: str  # the model id the workers serve (Hugging Face id or a path in the image)
    name: str = "lamport-pd"
    images: dict[str, str] = field(default_factory=dict)  # role (or frontend) -> image
    node_selectors: dict[str, dict[str, str]] = field(default_factory=dict)  # role -> labels
    gpu_resources: dict[str, str] = field(default_factory=dict)  # role -> resource name

    def image(self, role: str) -> str:
        return self.images.get(role, f"REPLACE_{role.upper()}_IMAGE")

    def gpu(self, role: str, plan_only: bool = False,
            profile: serving.Profile | None = None) -> str:  # fmt: skip
        """The accelerator resource: given; else, for a vLLM role, its machine's vLLM serving
        profile's, or ``nvidia.com/gpu`` without one; else a placeholder for a plan-only role
        (no vLLM runs it, so the vLLM profile says nothing about its device plugin)."""
        if role in self.gpu_resources:
            return self.gpu_resources[role]
        if plan_only:
            return "REPLACE_ACCELERATOR_RESOURCE"
        if profile is not None and profile.device_resource is not None:
            return profile.device_resource
        return "nvidia.com/gpu"


@dataclass
class _Role:
    name: str
    replicas: int
    devices: int
    args: list[str] | None  # None: plan-only
    env: dict[str, str]
    machine: str
    why_plan_only: str = ""
    profile: serving.Profile | None = None  # the machine's shipped vLLM serving profile


def _devices_per_node(path: str) -> int | None:
    """Devices per host of the machine file (up to its ``node`` or ``server`` level), or None
    when the file isn't here."""
    try:
        m = machine.load(path).data
    except (OSError, ValueError):
        return None
    n = 1
    for level in m["topology"]:
        n *= max(1, int(level["devices"]))
        if level["level"] in ("node", "server"):
            return n
    return n


def _roles(rec: dict[str, Any]) -> tuple[list[_Role], list[str]]:
    """The record's roles as workers, and notes for the operator."""
    if rec.get("kind") == "afd":
        raise ExportError("an afd record's attention and FFN roles aren't exported yet: Dynamo "
                          "and llm-d deploy prefill and decode workers only")  # fmt: skip
    if rec.get("kind") == "graph":
        raise ExportError("a graph record's roles span several pools; Dynamo and llm-d are "
                          "exported for one prefill and one decode role yet")  # fmt: skip
    if rec.get("kind") not in ("disaggregated", "paired"):
        raise ExportError(f"a {rec.get('kind')} record has no prefill and decode pools; launch "
                          "it with lamport serve")  # fmt: skip
    for link in rec["links"]:
        conv = link.get("kv_conversion")
        if conv:
            raise ExportError(f"the KV is converted from {conv['from']} to {conv['to']} between "
                              "the roles; vLLM's NIXL connector sends it as it is, so both "
                              "roles need one KV format")  # fmt: skip
    out, notes = [], []
    by_kind = {r.get("kind", r["name"]): r for r in rec["roles"]}
    for name in _ROLES:
        r = by_kind[name]
        machine_name = r["plan"]["provenance"]["machine"]
        profile = serving.for_machine(machine_name, "vllm")
        if profile is None:
            notes.append(f"{name}: no vLLM serving profile for {machine_name} (serving/); "
                         "assumed nvidia.com/gpu and NIXL over UCX from CUDA memory")  # fmt: skip
        launch = r.get("launch", {})
        lv = launch.get("vllm")
        if lv is None:
            engines = ", ".join(sorted(launch)) or "none"
            why = (f"no vLLM launch for {machine_name} (engines in the record: {engines}); "
                   "supply the worker that runs it")  # fmt: skip
            out.append(_Role(name, int(r["instances"]), int(r["devices_per_instance"]), None, {},
                             machine_name, why, profile))  # fmt: skip
            notes.append(f"{name}: plan-only, {why}")
            continue
        if not lv["realisable"]:
            raise ExportError(f"{name}: vLLM can't run the plan as planned: "
                              + "; ".join(lv["unrealised"]))  # fmt: skip
        per_node = _devices_per_node(r["machine_path"])
        if per_node is not None and lv["devices_per_replica"] > per_node:
            raise ExportError(f"{name}: an instance spans {lv['devices_per_replica']} devices, "
                              f"more than one {machine_name} node holds ({per_node}); multi-node "
                              "workers aren't exported yet")  # fmt: skip
        if per_node is None:
            notes.append(f"{name}: {r['machine_path']} not found; not checked that an instance "
                         "fits one node")  # fmt: skip
        env = {k: v for k, v in lv["env"].items() if k not in _DROP_ENV}
        out.append(_Role(name, int(lv["replicas"]), int(lv["devices_per_replica"]),
                         list(lv["args"]), env, machine_name, profile=profile))  # fmt: skip
        notes.extend(f"{name}: {a}" for a in lv["approximations"] if not a.startswith(_ROUTED))
    return out, notes


def _label(s: str) -> str:
    """A Kubernetes label value: 63 characters of ``[A-Za-z0-9_.-]``."""
    return re.sub(r"[^A-Za-z0-9_.-]", "-", s).strip("-_.")[:63] or "model"


def _resources(gpu: str, n: int) -> dict[str, Any]:
    return {"limits": {gpu: str(n)}, "requests": {gpu: str(n)}}


def _env(env: dict[str, str]) -> list[dict[str, str]]:
    return [{"name": k, "value": v} for k, v in sorted(env.items())]


def _pod_spec(role: _Role, opts: Options, container: dict[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = {"containers": [container]}
    sel = opts.node_selectors.get(role.name)
    if sel:
        spec["nodeSelector"] = dict(sel)
    return spec


def dynamo(rec: dict[str, Any], opts: Options) -> tuple[dict[str, Any], list[str]]:
    """A ``DynamoGraphDeployment`` for the record, and notes."""
    roles, notes = _roles(rec)
    components: list[dict[str, Any]] = [{
        "name": "Frontend",
        "type": "frontend",
        "replicas": 1,
        "podTemplate": {"spec": {"containers": [{"name": "main",
                                                 "image": opts.image("frontend")}]}},
    }]  # fmt: skip
    for role in roles:
        res = _resources(opts.gpu(role.name, role.args is None, role.profile), role.devices)
        c: dict[str, Any] = {"name": "main", "image": opts.image(role.name), "resources": res}
        meta: dict[str, Any] = {}
        if role.args is None:
            meta = {"annotations": {PLAN_ONLY: role.why_plan_only}}
        else:
            c["command"] = ["python3", "-m", "dynamo.vllm"]
            c["args"] = ["--model", opts.model, "--disaggregation-mode", role.name, *role.args]
            c["envFrom"] = [{"secretRef": {"name": "hf-token-secret"}}]
            if role.env:
                c["env"] = _env(role.env)
        pod: dict[str, Any] = {"spec": _pod_spec(role, opts, c)}
        if meta:
            pod["metadata"] = meta
        components.append({"name": role.name, "type": role.name, "replicas": role.replicas,
                           "podTemplate": pod})  # fmt: skip
    doc = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": opts.name, "labels": _provenance_labels(rec)},
        "spec": {"components": components},
    }
    return doc, notes


def _provenance_labels(rec: dict[str, Any]) -> dict[str, str]:
    return {"lamport.inferphysics.dev/kind": rec["kind"],
            "lamport.inferphysics.dev/version": _label(rec["lamport_version"])}  # fmt: skip


def _llmd_labels(opts: Options, model: str, role: str | None = None) -> dict[str, str]:
    labels = {
        "llm-d.ai/inference-serving": "true",
        "llm-d.ai/guide": _label(opts.name),
        "llm-d.ai/engine-type": "vllm",
        "llm-d.ai/model": _label(model.rsplit("/", 1)[-1]),
    }
    if role:
        labels["llm-d.ai/role"] = role
    return labels


def _probe(path: str, **kw: int) -> dict[str, Any]:
    return {"httpGet": {"path": path, "port": "modelserver"}, **kw}


_KV = {"prefill": "kv_producer", "decode": "kv_consumer"}


def _llmd_args(role: _Role, model: str) -> list[str]:
    """vLLM arguments: the record's, with the NIXL config llm-d's guide uses, and decode
    behind the routing sidecar (vLLM on 8200, the sidecar on 8000)."""
    args, skip = [model], False
    assert role.args is not None
    for a in role.args:
        if skip:
            skip = False
            continue
        if a in ("--kv-transfer-config", "--port"):
            skip = True
            continue
        args.append(a)
    kc = role.profile.kv_connector if role.profile is not None else None
    if kc is None:
        kc = serving.KvConnector("NixlConnector", "cuda", ("UCX",))
    kv: dict[str, Any] = {"kv_connector": kc.name, "kv_role": _KV[role.name]}
    if kc.buffer_device is not None:
        kv["kv_buffer_device"] = kc.buffer_device
    if kc.backends:
        kv["kv_connector_extra_config"] = {"backends": list(kc.backends)}
    args += ["--kv-transfer-config", json.dumps(kv, separators=(",", ":"))]
    if role.name == "decode":
        args.append("--port=8200")
    return args


def _llmd_role(role: _Role, opts: Options) -> dict[str, Any]:
    port = 8200 if role.name == "decode" else 8000
    res = _resources(opts.gpu(role.name, role.args is None, role.profile), role.devices)
    c: dict[str, Any] = {"name": "modelserver", "image": opts.image(role.name), "resources": res}
    meta: dict[str, Any] = {"labels": _llmd_labels(opts, opts.model, role.name)}
    if role.args is None:
        meta["annotations"] = {PLAN_ONLY: role.why_plan_only}
    else:
        c.update({
            "command": ["vllm", "serve"],
            "args": _llmd_args(role, opts.model),
            "env": [
                {"name": "HF_TOKEN",
                 "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}},
                {"name": "VLLM_NIXL_SIDE_CHANNEL_HOST",
                 "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                {"name": "VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "value": "120"},
                *_env(role.env),
            ],
            "ports": [{"name": "modelserver", "containerPort": port, "protocol": "TCP"},
                      {"name": "nixl", "containerPort": 5600, "protocol": "TCP"}],
            "startupProbe": _probe("/v1/models", initialDelaySeconds=15, periodSeconds=30,
                                   timeoutSeconds=5, failureThreshold=120),
            "livenessProbe": _probe("/health", periodSeconds=10, timeoutSeconds=5,
                                    failureThreshold=3),
            "readinessProbe": _probe("/v1/models", periodSeconds=5, timeoutSeconds=2,
                                     failureThreshold=3),
            "volumeMounts": [{"mountPath": "/dev/shm", "name": "shm"}],
        })  # fmt: skip
    spec: dict[str, Any] = _pod_spec(role, opts, c)
    if role.args is not None:
        spec["volumes"] = [{"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "20Gi"}}]
    if role.name == "decode" and role.args is not None:
        spec["initContainers"] = [{
            "name": "routing-proxy",
            "image": opts.images.get("sidecar", "REPLACE_ROUTING_SIDECAR_IMAGE"),
            "args": ["--port=8000", "--kv-connector=nixlv2", "--zap-log-level=1",
                     "--secure-serving=false"],
            "ports": [{"name": "sidecar", "containerPort": 8000, "protocol": "TCP"}],
            "restartPolicy": "Always",
            "securityContext": {"allowPrivilegeEscalation": False, "runAsNonRoot": True},
        }]  # fmt: skip
    return {
        "name": role.name,
        "spec": {
            "replicas": role.replicas,
            "groupIdentity": "Hash",
            "leaderWorkerTemplate": {"size": 1,
                                     "workerTemplate": {"metadata": meta, "spec": spec}},
        },
    }  # fmt: skip


def _epp_config(prefill_tokens_per_s: float | None) -> str:
    plugins: list[dict[str, Any]] = [
        {"type": "always-disagg-pd-decider"},
        {"type": "disagg-profile-handler",
         "parameters": {"deciders": {"prefill": "always-disagg-pd-decider"}}},
        {"type": "prefill-filter"},
        {"type": "decode-filter"},
        {"type": "approx-prefix-cache-producer",
         "parameters": {"maxPrefixTokensToMatch": 131072}},
        {"type": "inflight-load-producer"},
        {"type": "prefix-cache-affinity-filter"},
        {"type": "token-load-scorer"},
        {"type": "active-request-scorer"},
        {"type": "max-score-picker"},
    ]  # fmt: skip
    if prefill_tokens_per_s is not None:
        plugins[6]["parameters"] = {"peakPrefillThroughput": round(prefill_tokens_per_s)}
    cfg = {
        "apiVersion": "llm-d.ai/v1",
        "kind": "EndpointPickerConfig",
        "plugins": plugins,
        "schedulingProfiles": [
            {"name": "prefill", "plugins": [{"pluginRef": p} for p in (
                "prefill-filter", "prefix-cache-affinity-filter", "token-load-scorer",
                "max-score-picker")]},
            {"name": "decode", "plugins": [{"pluginRef": p} for p in (
                "decode-filter", "active-request-scorer", "max-score-picker")]},
        ],
    }  # fmt: skip
    return dump(cfg)


def llm_d(rec: dict[str, Any], opts: Options) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """llm-d's ``DisaggregatedSet`` and router Helm values for the record, and notes."""
    roles, notes = _roles(rec)
    pre = next(r for r in rec["roles"] if r["name"] == "prefill")
    tps = pre.get("prefill_tokens_per_s")
    if tps is not None:
        notes.append(f"router: peakPrefillThroughput {round(tps)} tokens/s is Lamport's "
                     "prediction for one prefill instance; re-measure it with llm-d's "
                     "guides/recipes/router/calibration")  # fmt: skip
    ds = {
        "apiVersion": "disaggregatedset.x-k8s.io/v1",
        "kind": "DisaggregatedSet",
        "metadata": {"name": opts.name,
                     "labels": {**_llmd_labels(opts, opts.model), **_provenance_labels(rec)}},
        "spec": {"slices": 1, "roles": [_llmd_role(r, opts) for r in roles]},
    }  # fmt: skip
    values = {
        "router": {
            "extraServicePorts": [{"name": "http", "port": 80, "protocol": "TCP",
                                   "targetPort": 8081}],
            "epp": {"replicas": 1, "pluginsConfigFile": "pd-config.yaml",
                    "pluginsCustomConfig": {"pd-config.yaml": _epp_config(tps)}},
            "modelServers": {"matchLabels": {"llm-d.ai/guide": _label(opts.name)}},
        },
    }  # fmt: skip
    return {"disaggregatedset.yaml": ds, "router-values.yaml": values}, notes


class _Dumper(yaml.SafeDumper):
    pass


def _str(d: yaml.SafeDumper, s: str) -> yaml.ScalarNode:
    style = "|" if "\n" in s else None
    return d.represent_scalar("tag:yaml.org,2002:str", s, style=style)


_Dumper.add_representer(str, _str)


def dump(doc: dict[str, Any], header: list[str] | None = None) -> str:
    """YAML text, multi-line strings as blocks, keys in the order given, after ``header``
    comment lines."""
    body = yaml.dump(doc, Dumper=_Dumper, sort_keys=False, width=100)
    return "".join(f"# {h}\n" for h in header or []) + body


def header(rec: dict[str, Any], target: dict[str, str], notes: list[str]) -> list[str]:
    """Comment lines: where the file came from, and the notes."""
    pred = rec["prediction"]
    lines = [
        f"Generated by lamport export from a deployment-v2 record ({rec['kind']}, Lamport "
        f"{rec['lamport_version']}).",
        f"Predicted {pred['requests_per_s']:.2f} req/s within the targets; "
        f"{pred['binding_role']} binds.",
        f"Follows {target['source']} ({target['version']}).",
    ]
    return lines + [f"note: {n}" for n in notes]
