__version__: str

def load_machine(path: str) -> tuple[str, str]: ...
def check_machine(path: str) -> tuple[str, str, str]: ...
def load_workload(path: str) -> tuple[str, str]: ...
def load_prices(path: str) -> tuple[str, str]: ...
def validate_deployment(text: str, device_counts_json: str) -> str: ...
def load_calibration(path: str) -> tuple[str, str]: ...
def machine_schema() -> str: ...
def parse_quantity(dim: str, text: str) -> float: ...
def legality(
    config_path: str, engines: list[str], devices: int, codesign: list[int] = ...
) -> str: ...
def model_spec(config_path: str) -> tuple[str, str]: ...
def step(
    config_path: str,
    machine_path: str,
    plan_json: str,
    state_json: str,
    calib_json: str = ...,
    hal: bool = ...,
) -> str: ...
def calibrate_kit(machine_path: str) -> str: ...
def calibrate_fit(measurements_path: str) -> str: ...
def solve_graph(
    graph_json: str,
    target_requests_per_s: float | None = ...,
    exact_pools: int | None = ...,
    exact_targets: int | None = ...,
) -> str | None: ...

class CostModel:
    @staticmethod
    def from_machine_json(
        config_path: str,
        machine_json: str,
        calib_json: str = ...,
        draft_config_path: str | None = ...,
    ) -> CostModel: ...
    def __init__(
        self,
        config_path: str,
        machine_path: str,
        calib_json: str = ...,
        calibration_path: str | None = ...,
        draft_config_path: str | None = ...,
    ) -> None: ...
    def step(self, plan_json: str, state_json: str, hal: bool = ...) -> str: ...
    def sampled_step(self, plan_json: str, state_json: str, prompts: int) -> str: ...
    def step_time(self, plan_json: str, state_json: str, hal: bool = ...) -> float | None: ...
    def cycle(self, plan_json: str, state_json: str, hal: bool = ...) -> float: ...
    def place(self, plan_json: str, state_json: str, mode: str = ...) -> str | None: ...
    def search(
        self,
        base_plan_json: str,
        state_json: str,
        devices: int,
        groups: list[int] = ...,
        mode: str = ...,
        prune: bool = ...,
        ttft_target_s: float | None = ...,
        ttft_prompt_tokens: int = ...,
        images_per_request: float = ...,
    ) -> str: ...
    def analyse(
        self,
        plan_json: str,
        state_json: str,
        hal: bool = ...,
        tpot_target_s: float | None = ...,
        usd_per_device_hour: float | None = ...,
        images_per_request: float = ...,
    ) -> str: ...
    def plan(
        self,
        base_plan_json: str,
        state_json: str,
        devices: int,
        groups: list[int] = ...,
        mode: str = ...,
        tpot_target_s: float | None = ...,
        with_export: bool = ...,
        engines: list[str] = ...,
        max_model_len: int | None = ...,
        usd_per_device_hour: float | None = ...,
        workload_sha256: str | None = ...,
        redundant_per_rank: list[int] = ...,
        uneven_pp: bool = ...,
        launch_options_json: str | None = ...,
        images_per_request: float = ...,
        exact_pp: bool = ...,
        knobs: list[str] = ...,
    ) -> str | None: ...
    def tp_units(self) -> str: ...
    def engine_refusals(self, engine: str, plan_json: str) -> str: ...
    def part(self, part: str) -> CostModel: ...
    def workload_state(self, path: str, kv_probability: float | None = ...) -> str: ...
