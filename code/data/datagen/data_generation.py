import numpy as np
import os
import time as time_module
import warnings
import logging
import types
import contextlib
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed
from tqdm import tqdm

# PyRK 라이브러리 임포트
from pyrk.utilities.ur import units
from pyrk.timer import Timer
from pyrk.th_component import THComponent
from pyrk.materials.material import Material
from pyrk.materials.liquid_material import LiquidMaterial
from pyrk.density_model import DensityModel
from pyrk.reactivity_insertion import ReactivityInsertion
from pyrk.db import database
from pyrk.inp import sim_info
from pyrk.db import database
from pyrk.inp import sim_info
# solve will be imported dynamically
import pyrk.driver
import traceback
import sys

# Debug logging setup
# Use an absolute path or simple filename
DEBUG_LOG_FILE = os.path.abspath(f"debug_log_{os.getpid()}.txt")

def log_error(msg):
    try:
        sys.stderr.write(f"\n[PATCH ERROR] {msg}\n")
        sys.stderr.flush()
        with open(DEBUG_LOG_FILE, "a") as f:
            f.write(msg + "\n")
    except:
        pass



def apply_patches():
    """Apply monkeypatches to pyrk driver to fix Quantity return issues."""
    import pyrk.driver
    
    # Check if already patched to avoid recursion if we want, but simple assignment is safe
    
    def patched_f_th(t, y_th, si):
        try:
            t_idx = si.timer.t_idx(t * units.seconds)
            f = np.zeros(shape=(si.n_components(),), dtype=float)
            power = si.y[t_idx][0]
            o_i = 1 + si.n_pg
            o_f = 1 + si.n_pg + si.n_dg
            omegas = si.y[t_idx][o_i:o_f]
            for idx, comp in enumerate(si.components):
                val = si.th.dtempdt(component=comp, power=power, omegas=omegas, t_idx=t_idx)
                if hasattr(val, 'magnitude'):
                    f[idx] = val.magnitude
                else:
                    f[idx] = val
            return f
        except Exception:
            log_error(f"Error in f_th:\n{traceback.format_exc()}")
            raise

    def patched_f_n(t, y, si):
        try:
            n_n = 1 + si.n_pg + si.n_dg
            if len(y) < n_n:
                raise ValueError(f'equation numbers {len(y)} should be at least {n_n}')
            end_pg = 1 + si.n_pg
            f = np.zeros(shape=(n_n,), dtype=float)
            i = 0
            
            val = si.ne.dpdt(si.timer.ts, si.components, y[0], y[1:end_pg])
            if hasattr(val, 'magnitude'):
                f[i] = val.magnitude
            else:
                f[i] = val
                
            for j in range(0, si.n_pg):
                i += 1
                val = si.ne.dzetadt(t, y[0], y[i], j)
                if hasattr(val, 'magnitude'):
                    f[i] = val.magnitude
                else:
                    f[i] = val
                    
            for k in range(0, si.n_dg):
                i += 1
                val = si.ne.dwdt(y[0], y[i], k)
                if hasattr(val, 'magnitude'):
                    f[i] = val.magnitude
                else:
                    f[i] = val
            return f
        except Exception:
            log_error(f"Error in f_n:\n{traceback.format_exc()}")
            raise

    pyrk.driver.f_th = patched_f_th
    pyrk.driver.f_n = patched_f_n

# Apply globally
apply_patches()

# ---------------------------------------------------------
# 0. 환경 설정
# ---------------------------------------------------------
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)

OUTPUT_FILE = "nuscale_transient_10k.npz"
TARGET_SAMPLES = 10000
NUM_WORKERS = max(1, os.cpu_count() - 2)

# 시뮬레이션 설정
T_FINAL = 300.0
DT = 1.0
N_TIMESTEPS = int(T_FINAL / DT) + 1

# 타임아웃 설정
TASK_TIMEOUT = 600  # 초 - 이 시간 초과하면 스킵

# 균일 랜덤 샘플링 범위
RHO_MIN = -0.020
RHO_MAX = -0.0001
DUR_MIN = 3.0
DUR_MAX = 40.0

RANDOM_SEED = 42

print("=" * 60)
print(f"🚀 NuScale Transient 데이터 생성기")
print(f"⚡ {NUM_WORKERS}개 워커 병렬 실행")
print("=" * 60)
print(f"📊 출력 형식:")
print(f"   • 파일: {OUTPUT_FILE}")
print(f"   • 타임스텝: {N_TIMESTEPS}개 (0~{T_FINAL}초, dt={DT}초)")
print(f"   • 변수: power(MW), T_fuel(°C), T_cool(°C)")
print(f"   • 목표 샘플: {TARGET_SAMPLES:,}개")
print(f"   • 타임아웃: {TASK_TIMEOUT}초/태스크")
print("-" * 60)


# ---------------------------------------------------------
# 1. 시뮬레이션 함수
# ---------------------------------------------------------
def run_single_scenario(args):
    """단일 시뮬레이션 실행 - 전체 transient 반환"""
    try:
        # 워커 프로세스에서 패치 재적용 (안전장치)
        apply_patches()
        
        # import solve AFTER applying patches to ensure it binds to modified globals
        from pyrk.driver import solve
        
        task_id, seed = args
        
        np.random.seed(seed)
        
        rho_target = np.random.uniform(RHO_MIN, RHO_MAX)
        duration_target = np.random.uniform(DUR_MIN, DUR_MAX)

        ti = Timer(t0=0*units.s, tf=T_FINAL*units.s, dt=DT*units.s)
        power_tot = 250e6 * units.watt

        H_FLOW_EQUILIBRIUM = 29492.3829
        h_fuel = 8500.0 * units.watt / (units.meter**2 * units.kelvin)
        A = 752.0 * units.meter**2
        T_cool_0 = 580.0 * units.kelvin
        T_fuel_0 = T_cool_0 + power_tot / (h_fuel * A)

        alpha_f = -3.0e-5 * units.delta_k / units.kelvin
        alpha_c = -20.0e-5 * units.delta_k / units.kelvin

        class UO2(Material):
            def __init__(self):
                super().__init__(name="uo2", k=3.0*units.watt/units.meter/units.kelvin,
                                 cp=310.0*units.joule/units.kg/units.kelvin,
                                 dm=DensityModel(a=10970.0*units.kg/units.meter**3, model="constant"))

        class Water(LiquidMaterial):
            def __init__(self):
                super().__init__(name="water", k=0.56*units.watt/units.meter/units.kelvin,
                                 cp=5600.0*units.joule/units.kg/units.kelvin,
                                 dm=DensityModel(a=720.0*units.kg/units.meter**3, model="constant"),
                                 mu=9.0e-5*units.pascal*units.second)

        fuel = THComponent(name="fuel", mat=UO2(), vol=3.0*units.meter**3, T0=T_fuel_0,
                           alpha_temp=alpha_f, timer=ti, heatgen=True, power_tot=power_tot)
        cool = THComponent(name="cool", mat=Water(), vol=15.0*units.meter**3, T0=T_cool_0,
                           alpha_temp=alpha_c, timer=ti)
        inlet = THComponent(name="inlet", mat=Water(), vol=15.0*units.meter**3, T0=553.0*units.kelvin,
                            alpha_temp=0.0*units.delta_k/units.kelvin, timer=ti)

        fuel.add_convection("cool", h=h_fuel, area=A)
        cool.add_convection("fuel", h=h_fuel, area=A)
        cool.add_convection("inlet", h=H_FLOW_EQUILIBRIUM*units.watt/units.meter**2/units.kelvin, area=A)

        class CustomRampReactivity(ReactivityInsertion):
            def __init__(self, timer, start_time, dur, total_rho):
                super().__init__(timer)
                self.start_time = start_time
                self.end_time = start_time + dur
                self.total_rho = total_rho
                self.slope = total_rho / dur

            def reactivity(self, t_idx=None):
                if t_idx is None:
                    t_idx = 0
                current_time = (self.timer.t0.magnitude + t_idx * self.timer.dt.magnitude)
                if current_time < self.start_time:
                    return 0.0 * units.delta_k
                elif self.start_time <= current_time < self.end_time:
                    dt = current_time - self.start_time
                    return (self.slope * dt) * units.delta_k
                else:
                    return self.total_rho * units.delta_k

        rho_ext = CustomRampReactivity(timer=ti, start_time=100.0,
                                       dur=duration_target, total_rho=rho_target)

        db_name = f"tmp_{task_id}_{os.getpid()}.h5"
        db = database.Database(db_name)
        si = sim_info.SimInfo(timer=ti, components=[fuel, cool, inlet],
                              iso="u235", e="thermal", n_precursors=6, n_decay=11,
                              rho_ext=rho_ext, feedback=True, db=db)

        with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
            # nsteps를 대폭 상향 조정 (복잡한 시나리오 대응)
            infile = types.SimpleNamespace(kappa=0.0, nsteps=500000)
            sol = solve(si=si, y=si.y, infile=infile)

        db.close_db()
        if os.path.exists(db_name):
            try:
                os.remove(db_name)
            except:
                pass

        sol = np.array(sol)
        
        power = sol[:, 0] * 250
        T_fuel = sol[:, -3] - 273.15
        T_cool = sol[:, -2] - 273.15

        # 검증
        if (np.any(T_fuel < -200) or np.any(T_cool < -200) or
            np.any(np.isnan(power)) or np.any(np.isinf(power))):
            return {'status': 'validation_error', 'id': task_id}

        return {
            'status': 'success',
            'id': task_id,
            'inputs': np.array([rho_target, duration_target]),
            'power': power,
            'T_fuel': T_fuel,
            'T_cool': T_cool
        }
    except Exception as e:
        return {'status': 'error', 'id': task_id if 'task_id' in locals() else -1, 'error': str(e), 'traceback': traceback.format_exc()}


# ---------------------------------------------------------
# 2. 메인 실행
# ---------------------------------------------------------
if __name__ == '__main__':
    print("데이터 생성 시작...\n")

    # 결과 저장용
    all_inputs = []
    all_power = []
    all_T_fuel = []
    all_T_cool = []

    start_time = time_module.time()
    success_count = 0
    failed_count = 0
    timeout_count = 0
    task_id = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # 초기 태스크 제출
        futures = {}
        for _ in range(NUM_WORKERS * 2):  # 워커의 2배만큼 미리 제출
            seed = RANDOM_SEED + task_id * 137
            future = executor.submit(run_single_scenario, (task_id, seed))
            futures[future] = task_id
            task_id += 1

        # TQDM으로 진행 상황 표시
        with tqdm(total=TARGET_SAMPLES, unit="sample", desc="Generating") as pbar:
            while success_count < TARGET_SAMPLES:
                # 완료된 태스크 처리
                done_futures = []
                for future in list(futures.keys()):
                    if future.done():
                        done_futures.append(future)

                if not done_futures:
                    # 아직 완료된 게 없으면 잠깐 대기
                    time_module.sleep(0.1)
                    
                    # 타임아웃 체크
                    for future, tid in list(futures.items()):
                        try:
                            result = future.result(timeout=0.01)
                        except TimeoutError:
                            # 아직 실행 중 - 나중에 다시 체크
                            pass
                        except Exception:
                            pass
                    continue

                for future in done_futures:
                    tid = futures.pop(future)
                    
                    try:
                        result = future.result(timeout=TASK_TIMEOUT)
                        
                        if result['status'] == 'success':
                            all_inputs.append(result['inputs'])
                            all_power.append(result['power'])
                            all_T_fuel.append(result['T_fuel'])
                            all_T_cool.append(result['T_cool'])
                            success_count += 1
                            pbar.update(1)
                        elif result['status'] == 'error':
                            failed_count += 1
                            if failed_count <= 5:
                                tqdm.write(f"\n[Error in Task {tid}] {result['error']}")
                                tqdm.write(result['traceback'])
                        elif result['status'] == 'validation_error':
                             failed_count += 1
                             if failed_count <= 5:
                                 tqdm.write(f"\n[Validation Error in Task {tid}] Data invalid (likely early crash). Check C-level logs/debug_log.txt.")
                        else:
                            failed_count += 1
                            
                    except TimeoutError:
                        timeout_count += 1
                        future.cancel()
                            
                    except Exception as e:
                        failed_count += 1
                        if failed_count <= 5:
                             tqdm.write(f"\n[Error processing future for Task {tid}]")
                             traceback.print_exc()

                    # 상태 업데이트
                    pbar.set_postfix({
                        "fail": failed_count,
                        "timeout": timeout_count
                    })

                    # 새 태스크 제출 (10k 채울 때까지)
                    if success_count + len(futures) < TARGET_SAMPLES + NUM_WORKERS: # queue buffer
                        current_pending = success_count + len(futures)
                        if current_pending < TARGET_SAMPLES:
                             seed = RANDOM_SEED + task_id * 137
                             new_future = executor.submit(run_single_scenario, (task_id, seed))
                             futures[new_future] = task_id
                             task_id += 1

    total_time = time_module.time() - start_time

    # NPZ 저장
    print("\n💾 NPZ 파일 저장 중...")
    
    times = np.linspace(0, T_FINAL, N_TIMESTEPS)
    inputs = np.array(all_inputs)
    power = np.array(all_power)
    T_fuel = np.array(all_T_fuel)
    T_cool = np.array(all_T_cool)

    np.savez_compressed(
        OUTPUT_FILE,
        times=times,
        inputs=inputs,
        power=power,
        T_fuel=T_fuel,
        T_cool=T_cool
    )

    file_size = os.path.getsize(OUTPUT_FILE) / 1e6

    print("\n" + "=" * 60)
    print(f"🎉 완료!")
    print(f"파일: {OUTPUT_FILE} ({file_size:.1f} MB)")
    print(f"시간: {total_time/60:.1f}분")
    print(f"✅ 성공: {success_count:,}개")
    print(f"❌ 실패: {failed_count}개 (검증 탈락)")
    print(f"⏰ 타임아웃: {timeout_count}개 ({TASK_TIMEOUT}초 초과)")
    print(f"📊 총 시도: {task_id}개")
    print(f"속도: {success_count/total_time:.2f} 샘플/초")
    print(f"\n📊 데이터 shape:")
    print(f"   • power: {power.shape}")
    print(f"   • T_fuel: {T_fuel.shape}")
    print(f"   • T_cool: {T_cool.shape}")
    print("=" * 60)