const $=id=>document.getElementById(id);
const sec=v=>v===undefined||v===null?'수신 전':`${Number(v).toFixed(1)}초 전`;
const oldest=(...values)=>{const known=values.filter(v=>v!==undefined&&v!==null);return known.length?Math.max(...known):undefined};
const num=(v,d=2)=>v===null||v===undefined?'—':Number(v).toFixed(d);
const mmss=s=>{if(s===null||s===undefined)return '—';s=Math.max(0,Math.round(s));return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`};
let controlToken='',pending=null;

function renderControl(control,status){
  const enabled=Boolean(control?.enabled);
  $('robot-controls').hidden=!enabled;
  if(!enabled){controlToken='';return}
  controlToken=control.token||'';
  const state=status.state||'';
  const busy=pending||control.busy;
  $('robot-start').disabled=!controlToken||Boolean(busy)||state!=='READY'||Boolean(status.readiness);
  $('robot-stop').disabled=!controlToken||busy==='stop'||!state||state==='FINISHED';
  const last=control.last;
  if(busy){$('control-state').textContent=busy==='start'?'시작 요청 중':'정지 요청 중';$('control-state').className=''}
  else if(last){
    $('control-state').textContent=`${last.action==='start'?'시작':'정지'} ${last.success?'수락':'거절'}`;
    $('control-state').className=last.success?'good':'bad';
    $('control-detail').textContent=last.message||'';
  }else{
    $('control-state').textContent=state==='READY'?(status.readiness?'준비 안 됨':'시작 가능'):'대기';
    $('control-state').className='';
  }
}
async function controlCommand(action){
  if(!controlToken||pending)return;
  pending=action;
  $('robot-start').disabled=true;
  $('control-detail').textContent=action==='start'?'시작 요청을 보내는 중…':'정지 요청을 보내는 중…';
  try{
    const response=await fetch(`/api/control/${action}`,{method:'POST',headers:{'Content-Type':'application/json','X-OSP-Control-Token':controlToken},body:'{}'});
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);
    $('control-detail').textContent=result.last?.message||'';
  }catch(error){
    $('control-state').textContent='요청 확인 필요';$('control-state').className='bad';$('control-detail').textContent=error.message;
  }finally{pending=null;poll()}
}
function rows(id,items){
  const parent=$(id);parent.replaceChildren();
  for(const [name,value,kind] of items){
    const dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=name;dd.textContent=String(value??'—');if(kind)dd.className=kind;
    parent.append(dt,dd);
  }
}
function image(id,empty,ready,age,limit,path,labelId){
  const img=$(id),placeholder=$(empty);
  if(ready&&age!==undefined){
    img.src=`${path}?t=${Date.now()}`;placeholder.hidden=true;
    img.onerror=()=>{placeholder.hidden=false;img.removeAttribute('src')};
  }else{placeholder.hidden=false;img.removeAttribute('src')}
  if(labelId){$(labelId).textContent=sec(age);$(labelId).classList.toggle('stale',age===undefined||age>limit)}
}
const cellNames={free:'빈 공간',occupied:'점유 셀',unknown:'미관측 셀',outside_map:'지도 밖',map_or_pose_unavailable:'지도 / TF 대기'};
function render(data){
  const ages=data.ages_s||{},status=data.status||{},scan=data.scan||{},cell=data.robot_cell||{};
  const sim=data.mode==='simulation';
  const statusLimit=sim?10:3,visualLimit=sim?15:5;
  $('board-title').textContent=sim?'시뮬레이션 주행 보드':'실물 주행 보드';
  $('board-subtitle').textContent=`${sim?'ROS 시뮬레이션 시간':'실물 ROS'} · ${data.control?.enabled?'보드에서 시작·정지':'읽기 전용'}`;
  renderControl(data.control,status);
  const live=(ages.mission_status!==undefined&&ages.mission_status<statusLimit)||(ages.scan!==undefined&&ages.scan<5);
  $('connection').textContent=live?'ROS 수신 중':'ROS 데이터 대기 / 끊김';
  $('connection').classList.toggle('offline',!live);
  const outcome=data.mission_display||{label:'상태 대기',detail:'',kind:''};
  $('mission-state').textContent=outcome.label;
  $('mission-state').className=ages.mission_status>statusLimit?'bad':outcome.kind;
  $('mission-detail').textContent=`${outcome.detail?outcome.detail+' · ':''}상태 ${sec(ages.mission_status)}`;
  const goal=data.goal;
  $('goal').textContent=goal?goal.label:'없음';
  $('goal-detail').textContent=goal?(goal.distance_m===null?'거리 계산 대기':`남은 직선거리 ${num(goal.distance_m)} m`):'다음 목표를 고르는 중이거나 대기';
  $('clock').textContent=status.elapsed===undefined?'—':`${mmss(status.elapsed)} / ${mmss(status.remaining)}`;
  $('clock-detail').textContent=status.time_source==='ros'?'시뮬레이션 시간 기준':status.elapsed===undefined?'미션 시작 전':'실제 경과 시간 기준';
  const markers=data.markers||{seen:[],confirmed:[],approached:[]};
  $('confirmed').textContent=`${markers.confirmed.length} / 3`;
  $('confirmed-detail').textContent=markers.confirmed.length?`ID ${markers.confirmed.join(', ')}`:markers.seen.length?`측정 중 ID ${markers.seen.join(', ')}`:'아직 없음';
  $('approached').textContent=`${markers.approached.length} / 3`;
  $('approached-detail').textContent=markers.approached.length?`ID ${markers.approached.join(', ')} · 1.9 m 이내 관측`:'1.9 m 이내에서 다시 보면 완료';
  const found=data.latest_confirmation;
  if(found&&data.server_time-found.time<15){
    $('marker-alert').textContent=`마커 확정: ID ${found.ids.join(', ')} · 현재 ${markers.confirmed.length} / 3`;
    $('marker-alert').hidden=false;
  }else $('marker-alert').hidden=true;
  rows('scan-details',[
    ['LiDAR',sec(ages.scan),ages.scan>3?'bad':''],
    ['최소 거리',scan.min_range_m===null||scan.min_range_m===undefined?'반사 없음':`${num(scan.min_range_m,3)} m`],
    ['LiDAR 기준 25 cm 미만',scan.within_25cm_from_laser??'—',scan.within_25cm_from_laser>0?'warn':''],
    ['로봇 위치 지도 셀',cellNames[cell.reason]||cell.reason||'—',cell.reason==='occupied'?'bad':''],
  ]);
  const pose=data.robot_pose,nav=status.last_navigation_result,collision=data.collision_monitor||{};
  rows('nav-details',[
    ['로봇 위치',pose?`${num(pose[0])}, ${num(pose[1])} m`:'TF 대기'],
    ['충돌 감시',collision.action||'개입 기록 없음',collision.action==='STOP'?'bad':collision.action&&collision.action!=='개입 없음'?'warn':''],
    ['Nav2 경로 갱신',`${data.plan_count||0}회`],
    ['마지막 Nav2 결과',nav?`${nav.accepted?'도착':'실패'} · 오차 ${num(nav.position_error_m)} m`:'—',nav&&!nav.accepted?'warn':''],
    ['관측 횟수',status.observed_views??'—'],
    ['정지 도착 / 정체',`${status.settled_arrivals??'—'} / ${status.translation_stalls??'—'}`,status.translation_stalls>0?'warn':''],
    ['뒤쪽 목표 회전',status.rear_turns??'—',status.rear_turns>0?'warn':''],
    ['센서 일시정지',status.health_pauses??'—',status.health_problem?'bad':''],
    ['보류한 마커',(status.deferred_targets||[]).join(', ')||'없음'],
  ]);
  rows('ages',[
    ['지도 / 그림',sec(oldest(ages.map,ages.map_image)),oldest(ages.map,ages.map_image)>visualLimit?'bad':''],
    ['로봇 TF',sec(data.pose_age_s),data.pose_age_s>3?'bad':''],
    ['카메라',sec(ages.camera),ages.camera>5?'bad':''],
    ['미션 상태',sec(ages.mission_status),ages.mission_status>statusLimit?'bad':''],
    ['Nav2 경로',sec(ages.plan)],
    ['충돌 감시(바뀔 때만 발행)',ages.collision_monitor===undefined?'변화 없음':sec(ages.collision_monitor)],
  ]);
  image('map-image','map-empty',data.map_ready,oldest(ages.map,ages.map_image),visualLimit,'/api/map.png','map-age');
  image('camera-image','camera-empty',data.camera_ready,ages.camera,visualLimit,'/api/camera.jpg','camera-age');
  image('scan-image','scan-empty',data.scan_ready,oldest(ages.scan,ages.scan_image),visualLimit,'/api/scan.png');
  $('source').textContent=`run ${status.run_id||'—'} · ${data.control?.enabled?'시작·정지 버튼 사용':'읽기 전용'}`;
  $('domain').textContent=`ROS_DOMAIN_ID ${data.ros_domain_id} · ${data.namespace||'루트 네임스페이스'}`;
  const warnings=[];
  if(!live)warnings.push('ROS 데이터가 갱신되지 않습니다. ROS_DOMAIN_ID·RMW와 로봇 bringup, mission.launch.py 실행을 확인하세요.');
  if(status.state==='READY'&&status.readiness)warnings.push(`미션 준비 안 됨: ${outcome.detail}`);
  if(status.health_problem)warnings.push(`센서 문제로 일시정지: ${status.health_problem}`);
  if(collision.action==='STOP')warnings.push('Nav2 충돌 감시가 STOP 상태입니다.');
  if(live&&ages.map!==undefined&&ages.map>visualLimit)warnings.push('지도가 갱신되지 않습니다. 표시된 경로는 오래된 지도 기준입니다.');
  if(live&&data.pose_age_s!==null&&data.pose_age_s>3)warnings.push('map→base_link TF가 3초 넘게 갱신되지 않았습니다.');
  $('warning').textContent=warnings.join(' ');$('warning').hidden=!warnings.length;
}
async function poll(){
  try{
    const response=await fetch('/api/state',{cache:'no-store'});
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  }catch(error){
    $('robot-start').disabled=true;
    $('connection').textContent='보드 서버 연결 끊김';$('connection').classList.add('offline');
    $('warning').textContent=`보드 서버 응답 없음: ${error.message}`;$('warning').hidden=false;
  }
}
$('map-fullscreen').addEventListener('click',()=>$('map-frame').requestFullscreen?.());
$('robot-start').addEventListener('click',()=>controlCommand('start'));
$('robot-stop').addEventListener('click',()=>controlCommand('stop'));
poll();setInterval(poll,1000);
