import json
import time
from tqdm import tqdm
from google import genai  # 최신 SDK import

import os
from dotenv import load_dotenv

# dotenv 파일 로드
load_dotenv()

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("GOOGLE_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")

MODEL_NAME = "gemini-3-flash-preview" 

# 클라이언트 초기화
client = genai.Client(api_key=API_KEY)

# 현재 스크립트의 절대 경로를 기준으로 파일 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, 'nuscale_analysis_results_arranged.json')
OUTPUT_FILE = os.path.join(BASE_DIR, 'nuscale_reasoning_augmented.json')

# ==========================================
# 2. 프롬프트 구성 함수
# ==========================================
def create_reasoning_prompt(item):
    inp = item['input']
    
    # 모델에게 역할을 부여하고, 숫자를 주면서 '이유'를 물어보는 프롬프트
    prompt = f"""
    You are a senior nuclear reactor operator. Analyze the following load-following maneuver.
    
    [Reactor State]
    - Initial Power: {inp['power_initial_MW']} MW
    - Target Power: {inp['power_final_MW']} MW
    - Safety Limit (Fuel Temp): {inp['T_fuel_max_C']} °C
    
    [Control Action Taken]
    - Reactivity Insertion: {inp['reactivity_pcm']} pcm
    - Insertion Duration: {inp['duration_s']} s
    
    [Task]
    Write a concise technical explanation (3-4 sentences) starting with the tag '[Reasoning]'.
    Explain WHY these specific control parameters (negative reactivity and duration) were chosen.
    Key points to mention:
    1. The magnitude of reactivity needed for the power defect.
    2. The role of 'Doppler feedback' in stabilization.
    3. The duration chosen to prevent thermal shock or overshoot.
    
    DO NOT output the parameters again. Just provide the reasoning text.
    """
    return prompt

# ==========================================
# 3. 메인 처리 루프
# ==========================================
def main():
    # 데이터 로드
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ 데이터를 로드했습니다. 총 {len(data)}개")
    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {INPUT_FILE}")
        return

    # 기존 진행 상황 확인 (Resume 기능)
    processed_data = []
    start_index = 0
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                processed_data = json.load(f)
            start_index = len(processed_data)
            print(f"🔄 기존 작업 파일 발견 via '{OUTPUT_FILE}'. {start_index}개부터 이어합니다.")
        except json.JSONDecodeError:
            print("⚠️ 기존 파일이 손상되었거나 비어있습니다. 처음부터 시작합니다.")
            processed_data = []

    if start_index >= len(data):
        print("🎉 모든 데이터가 이미 처리되었습니다.")
        return

    print(f"🚀 Reasoning 생성 시작 ({start_index}/{len(data)} 부터, Model: {MODEL_NAME})...")

    # 진행률 표시줄(tqdm)과 함께 루프 실행
    # initial=start_index 로 설정하여 tqdm이 올바른 위치에서 시작하도록 함
    for i in tqdm(range(start_index, len(data)), initial=start_index, total=len(data)):
        item = data[i]
        try:
            # (1) 프롬프트 생성
            prompt_text = create_reasoning_prompt(item)
            
            # (2) API 호출 (최신 SDK 방식)
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt_text
            )
            
            reasoning_text = response.text.strip()
            
            # (3) 데이터 병합: [Reasoning] + \n\n + [Original Output]
            original_output = item['output']
            
            # 만약 모델이 [Reasoning] 태그를 빼먹었으면 강제로 붙임
            if not reasoning_text.startswith("[Reasoning]"):
                reasoning_text = f"[Reasoning]\n{reasoning_text}"
                
            new_output = f"{reasoning_text}\n\n{original_output}"
            
            # (4) 결과 저장용 객체 생성
            new_item = item.copy()
            new_item['output'] = new_output
            processed_data.append(new_item)
            
            # 매번 저장 (Immediate Save)
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, indent=2, ensure_ascii=False)
            
            # 속도 조절 (API 리밋 방지용, 필요시 조절)
            time.sleep(0.05)
            
        except KeyboardInterrupt:
             print("\n🛑 사용자에 의해 중단되었습니다. 현재까지의 작업은 저장되었습니다.")
             break
             
        except Exception as e:
            print(f"\n⚠️ Error at index {i}: {e}")
            # 에러 발생 시 원본 데이터를 그대로 유지 (데이터 손실 방지)
            processed_data.append(item)
            
            # error 시에도 저장해야 함
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, indent=2, ensure_ascii=False)

            time.sleep(2) # 에러나면 잠깐 대기

    print(f"\n🎉 작업 완료! '{OUTPUT_FILE}' 파일에 저장되었습니다.")

if __name__ == "__main__":
    main()