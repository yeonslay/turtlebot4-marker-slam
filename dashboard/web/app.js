const byId = id => document.getElementById(id);
const layerButtons = [...document.querySelectorAll("[data-layer]")];
const layers = {
  map: { title: "SLAM 지도", topic: "/map" },
  global_costmap: { title: "전역 비용 지도", topic: "/global_costmap/costmap" },
  local_costmap: { title: "로컬 비용 지도", topic: "/local_costmap/costmap" }
};
const cellNames = {
  free: "빈 공간", occupied: "점유", unknown: "미관측", inflated: "팽창 영역",
  inscribed: "몸체 충돌 범위", lethal: "장애물", outside_map: "격자 밖",
  map_or_pose_unavailable: "TF 대기"
};
let selectedLayer = "map";
let lastState;
let controlToken = "";
let pendingControl;
let polling = false;

function seconds(value) {
  return value == null ? "수신 전" : `${Math.max(0, value).toFixed(1)}초 전`;
}

function number(value, digits = 2) {
  return value == null ? "—" : Number(value).toFixed(digits);
}

function timeLabel(seconds) {
  if (seconds == null) return "—";
  const duration = Math.max(0, Math.round(seconds));
  return `${Math.floor(duration / 60)}:${String(duration % 60).padStart(2, "0")}`;
}

function ageLabel(id, value, limit) {
  const badge = byId(id);
  badge.textContent = seconds(value);
  badge.classList.toggle("stale", value != null && value > limit);
}

function rows(id, items) {
  byId(id).replaceChildren(...items.flatMap(([name, value, kind]) => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = name;
    detail.textContent = String(value ?? "—");
    if (kind) detail.className = kind;
    return [term, detail];
  }));
}

function image(id, empty, ready, url, time) {
  const target = byId(id);
  const placeholder = byId(empty);
  if (ready) {
    target.src = `${url}?t=${time}`;
    placeholder.hidden = true;
    target.onerror = () => {
      placeholder.hidden = false;
      target.removeAttribute("src");
    };
  } else {
    target.removeAttribute("src");
    placeholder.hidden = false;
  }
}

function renderControl(control, status, statusStale) {
  const enabled = Boolean(control.enabled);
  byId("robot-controls").hidden = !enabled;
  controlToken = enabled ? control.token || "" : "";
  if (!enabled) return;
  const busy = pendingControl || control.busy;
  byId("robot-start").disabled = !controlToken || Boolean(busy) || statusStale
    || status.state !== "READY" || Boolean(status.readiness);
  byId("robot-stop").disabled = !controlToken || Boolean(busy) || !status.state || status.state === "FINISHED";
  const prepare = byId("robot-prepare");
  prepare.hidden = !control.prepare_enabled;
  prepare.disabled = !controlToken || Boolean(busy) || statusStale || !["READY", "FINISHED"].includes(status.state);
  const detail = byId("control-detail");
  if (busy) {
    detail.textContent = busy === "prepare" ? "준비 중 · 노트북 터미널 확인" : busy === "start" ? "시작 요청 중" : "정지 요청 중";
  } else if (status.state === "READY" && !status.readiness) {
    detail.textContent = "시작 가능";
  } else if (control.last) {
    detail.textContent = control.last.message;
  } else {
    detail.textContent = status.state === "READY" && !status.readiness ? "시작 가능" : "제어 대기";
  }
}

async function controlCommand(action) {
  if (!controlToken || pendingControl) return;
  pendingControl = action;
  byId("robot-start").disabled = true;
  byId("robot-stop").disabled = true;
  byId("control-detail").textContent = action === "prepare" ? "준비 중 · 노트북 터미널 확인" : action === "start" ? "시작 요청 중" : "정지 요청 중";
  try {
    const response = await fetch(`/api/control/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-OSP-Control-Token": controlToken },
      body: "{}"
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    byId("control-detail").textContent = result.last?.message || "응답 수신";
  } catch (error) {
    byId("control-detail").textContent = error.message;
    return;
  } finally {
    pendingControl = null;
  }
  poll();
}

function renderMap(data) {
  const selection = layers[selectedLayer];
  const layer = data?.map_layers?.[selectedLayer];
  const age = data?.ages_s?.[selectedLayer];
  const limit = data?.mode === "simulation" ? 15 : 5;
  const source = layer?.topic || selection.topic;
  byId("map-source").textContent = layer?.frame_id ? `${source} · ${layer.frame_id}` : source;
  byId("map-empty").textContent = `${source} 수신 대기`;
  byId("map-image").alt = `실시간 ${selection.title}`;
  byId("map-geometry").textContent = layer?.ready
    ? `${number(layer.width_m, 1)} × ${number(layer.height_m, 1)}m · ${number(layer.resolution, 3)}m/셀`
    : "격자 수신 대기";
  const cell = layer?.robot_cell;
  byId("map-cell").textContent = cell
    ? `로봇 위치 · ${cellNames[cell.reason] ?? cell.reason}${cell.value == null ? "" : ` (${cell.value})`}`
    : "로봇 위치 셀 대기";
  const notices = [];
  if (age != null && age > limit) notices.push("선택한 지도 데이터가 갱신되지 않고 있습니다.");
  if (layer?.aligned === false) notices.push("지도 좌표 변환 대기 중입니다. 경로·목표·마커 표시를 숨겼습니다.");
  if (layer?.pose_available === false) notices.push("로봇 위치 TF를 기다리는 중입니다.");
  const notice = byId("map-notice");
  notice.hidden = !notices.length;
  notice.textContent = notices.join(" ");
  byId("slam-legend").hidden = selectedLayer !== "map";
  for (const item of document.querySelectorAll(".cost-legend")) item.hidden = selectedLayer === "map";
  for (const button of layerButtons) button.setAttribute("aria-pressed", String(button.dataset.layer === selectedLayer));
  ageLabel("map-age", age, limit);
  image("map-image", "map-empty", layer?.ready, `/api/${selectedLayer}.png`, data?.server_time);
}

function renderMarkers(markers, found, serverTime) {
  const { seen = [], confirmed = [], approached = [] } = markers;
  byId("marker-progress").textContent = `확정 ${confirmed.length} / 3 · 접근 ${approached.length} / 3`;
  const ids = [...new Set([...seen, ...confirmed, ...approached])].sort((a, b) => a - b);
  const list = byId("marker-list");
  list.replaceChildren(...ids.map(id => {
    const item = document.createElement("li");
    const done = approached.includes(id);
    const fixed = confirmed.includes(id);
    item.className = done ? "good" : fixed ? "warn" : "muted";
    item.textContent = `ID ${id} · ${done ? "접근" : fixed ? "확정" : "측정 중"}`;
    return item;
  }));
  const alert = byId("marker-alert");
  alert.hidden = !found || serverTime - found.time >= 12;
  if (!alert.hidden) {
    const message = `마커 확정 · ID ${found.ids.join(", ")}`;
    if (alert.textContent !== message) alert.textContent = message;
  }
}

function renderDiagnostics(data) {
  const { ages_s: ages = {}, planning = {}, status = {}, scan = {} } = data;
  rows("scan-details", [
    ["최소 반사 거리", scan.min_range_m == null ? "—" : `${number(scan.min_range_m, 3)}m`],
    ["LiDAR에서 25cm 미만", scan.within_25cm_from_laser, scan.within_25cm_from_laser > 0 ? "warn" : ""],
    ["유효 반사점", scan.valid_returns]
  ]);
  rows("planning-details", [
    ["경계 / 관측 위치 후보", `${planning.frontier_candidates ?? "—"} / ${planning.surface_candidates ?? "—"}`],
    ["선택 가능한 후보", planning.feasible_candidates],
    ["미방문 구역 후보", planning.unvisited_region_candidates],
    ["미방문 구역 우선 이동", planning.selection_policy === "unvisited_region" ? "진행 중" : "—"],
    ["비용 지도로 제외된 셀", planning.nav2_filtered_goal_cells],
    ["시간 부족으로 제외된 후보", planning.out_of_time_candidates],
    ["현재 목표에서 예상하는 새 면", planning.expected_new_surface_samples],
    ["후보 제외 사유", planning.rejection_reason]
  ]);
  const pose = data.robot_pose;
  const nav = status.last_navigation_result;
  rows("nav-details", [
    ["로봇 위치", pose ? `${number(pose[0])}, ${number(pose[1])}m` : "TF 대기"],
    ["Nav2 경로 갱신", `${data.plan_count ?? 0}회`],
    ["마지막 도착 판정", nav ? `${nav.accepted ? "도착" : "실패"} · 오차 ${number(nav.position_error_m)}m` : "—"],
    ["현재 목표 재시도", status.navigation_retries],
    ["최근 Nav2 오류", nav?.error_code ? `${nav.error_code} · ${nav.error_msg || ""}` : "—"],
    ["관측 횟수", status.observed_views],
    ["정지 도착 / 이동 정체", `${status.settled_arrivals ?? "—"} / ${status.translation_stalls ?? "—"}`],
    ["뒤쪽 목표 회전 / 센서 일시정지", `${status.rear_turns ?? "—"} / ${status.health_pauses ?? "—"}`],
    ["보류한 마커", (status.deferred_targets || []).join(", ") || "없음"]
  ]);
  rows("ages", [
    ["SLAM 지도", seconds(ages.map)],
    ["전역 비용 지도", seconds(ages.global_costmap)],
    ["로컬 비용 지도", seconds(ages.local_costmap)],
    ["로봇 TF", seconds(data.pose_age_s)],
    ["RGB / LiDAR", `${seconds(ages.camera)} / ${seconds(ages.scan)}`],
    ["미션 상태 / Nav2 경로", `${seconds(ages.mission_status)} / ${seconds(ages.plan)}`]
  ]);
}

function render(data) {
  const { ages_s: ages = {}, status = {}, mission_display: mission = {}, collision_monitor: collision, goal } = data;
  const sim = data.mode === "simulation";
  const stateLimit = sim ? 10 : 3;
  const statusStale = ages.mission_status != null && ages.mission_status > stateLimit;
  const live = ages.mission_status < stateLimit || ages.scan < 5;
  const control = data.control || {};
  byId("board-subtitle").textContent = `${sim ? "시뮬레이션" : "실기"} · ${control.enabled ? "미션 제어 사용" : "읽기 전용"}`;
  byId("connection").textContent = live ? "ROS 수신 중" : "ROS 데이터 대기";
  byId("connection").classList.toggle("offline", !live);
  byId("mission-state").textContent = mission.label || "수신 대기";
  byId("mission-state").className = statusStale ? "bad" : mission.kind || "";
  byId("mission-detail").textContent = [mission.detail, seconds(ages.mission_status)].filter(Boolean).join(" · ");
  byId("clock").textContent = `${timeLabel(status.elapsed)} / ${timeLabel(status.remaining)}`;
  byId("clock-detail").textContent = status.elapsed == null ? "미션 시작 전" : status.time_source === "ros" ? "시뮬레이션 시간" : "실제 경과 시간";
  byId("collision-state").textContent = collision?.action || "이벤트 대기";
  byId("collision-state").className = collision?.action === "STOP" ? "bad" : collision?.action_type > 0 ? "warn" : "";
  byId("collision-detail").textContent = collision
    ? [collision.polygon, seconds(ages.collision_monitor)].filter(Boolean).join(" · ")
    : "상태가 바뀔 때 수신";
  byId("goal").textContent = goal?.label || "현재 목표 없음";
  byId("goal-distance").textContent = goal?.distance_m == null ? "—" : `${number(goal.distance_m)}m`;
  byId("goal-detail").textContent = goal
    ? `목표 좌표 ${number(goal.x)}, ${number(goal.y)}m · 직선거리 표시`
    : "다음 목표 계산 또는 대기 중";
  const battery = data.battery || {};
  byId("battery-level").textContent = battery.percentage == null ? "—" : `${battery.percentage}%`;
  byId("battery-level").className = battery.stale ? "warn" : "";
  byId("battery-detail").textContent = [battery.state || "수신 대기",
    battery.age_s == null ? null : `${number(battery.age_s, 1)}초 전`,
    !battery.stale && battery.current != null ? `${number(battery.current, 2)}A` : null
  ].filter(Boolean).join(" · ");
  renderControl(control, status, statusStale);
  renderMarkers(data.markers || {}, data.latest_confirmation, data.server_time);
  renderMap(data);
  ageLabel("camera-age", ages.camera, sim ? 15 : 5);
  ageLabel("scan-age", ages.scan, sim ? 15 : 5);
  image("camera-image", "camera-empty", data.camera_ready, "/api/camera.jpg", data.server_time);
  image("scan-image", "scan-empty", data.scan_ready, "/api/scan.png", data.server_time);
  renderDiagnostics(data);
  byId("source").textContent = `실행 ${status.run_id || "—"}`;
  byId("domain").textContent = `ROS_DOMAIN_ID ${data.ros_domain_id} · ${data.namespace || "기본 네임스페이스"}`;
  const warnings = [];
  if (!live) warnings.push("ROS 데이터를 기다리는 중입니다. ROS 도메인과 미션 실행 상태를 확인하세요.");
  if (status.health_problem) warnings.push(mission.detail || `센서 일시정지 · ${status.health_problem}`);
  if (statusStale && live) warnings.push("미션 상태가 갱신되지 않고 있습니다.");
  if (collision?.action === "STOP") warnings.push("Nav2 충돌 감시가 정지 상태입니다.");
  byId("warning").textContent = warnings.join(" ");
  byId("warning").hidden = !warnings.length;
}

async function poll() {
  if (polling) return;
  polling = true;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    lastState = await response.json();
    render(lastState);
  } catch (error) {
    byId("robot-start").disabled = true;
    byId("battery-detail").textContent = "보드 연결 끊김 · 마지막 값";
    byId("battery-level").className = "warn";
    byId("connection").textContent = "보드 연결 끊김";
    byId("connection").classList.add("offline");
    byId("warning").textContent = `보드 서버 응답 없음 · ${error.message}`;
    byId("warning").hidden = false;
  } finally {
    polling = false;
  }
}

for (const button of layerButtons) {
  button.addEventListener("click", () => {
    selectedLayer = button.dataset.layer;
    renderMap(lastState);
  });
}
byId("map-fullscreen").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen?.();
  else byId("map-panel").requestFullscreen?.();
});
document.addEventListener("fullscreenchange", () => {
  byId("map-fullscreen").textContent = document.fullscreenElement ? "전체 화면 닫기" : "전체 화면";
});
byId("robot-prepare").addEventListener("click", () => controlCommand("prepare"));
byId("robot-start").addEventListener("click", () => controlCommand("start"));
byId("robot-stop").addEventListener("click", () => controlCommand("stop"));
poll();
setInterval(poll, 1000);
