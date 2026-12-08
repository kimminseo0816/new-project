"""Write gpu_usage.md: every Slurm job of this project, with the GPU it ran on and for how long.

Usage:  python3 scripts/gpu_usage.py        (run on the cluster login node; reads sacct)

Jobs are found by name (np-*). GPU-hours = number of GPUs x elapsed time. Running jobs are
listed with the time used so far, so rerun this after jobs finish.
"""
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WHAT = {
    "np-download": "환경 구축, 모델 다운로드 (GPU 없음)", "np-day1": "모델 동작 점검, 속도 측정",
    "np-validate": "채점 코드 검증 (GPT-2, RoBERTa), LLaDA 첫 표 300쌍", "np-gpu": "LLaDA 300쌍 표 float32",
    "np-smoke": "LLaDA 시작 토큰 점검", "np-startopts": "LLaDA 표, 앞뒤 토큰 10가지 조합 (개발용)",
    "np-qwen": "Qwen 전체 BLiMP 채점", "np-fp32": "LLaDA 표 float32 (개발용)", "np-fetch": "공식 코드 내려받기 (GPU 없음)",
    "np-analyze": "중간 분석 (GPU 없음)", "np-official": "LLaDA 공식 코드와 비교",
    "np-pilot": "Dream 밀림 확인, 직접 채점 점검", "np-dream-tab": "Dream 표, 앞뒤 토큰 8가지 조합 (개발용)",
    "np-dream-tab32": "Dream 표 float32 (개발용)", "np-dream-dir": "Dream 직접 채점 (개발용 6,700쌍)",
    "np-dream-c32": "Dream 자신 있는 것부터 float32 (개발용)", "np-llada-dir": "LLaDA 직접 채점 (개발용 6,700쌍)",
    "np-llada-c32": "LLaDA 자신 있는 것부터 float32 (개발용)",
    "np-dream-test-dir": "Dream 직접 채점 (보류 집합 60,300쌍)", "np-dream-test-c32": "Dream 자신 있는 것부터 float32 (보류 집합)",
    "np-dream-test-tab": "Dream 표 (보류 집합, 8토큰 이하)", "np-llada-test-dir": "LLaDA 직접 채점 (보류 집합 60,300쌍)",
    "np-llada-test-c32": "LLaDA 자신 있는 것부터 float32 (보류 집합)", "np-llada-test-tab": "LLaDA 표 (보류 집합, 8토큰 이하)",
    "np-analyze-test": "보류 집합 분석 (GPU 없음)",
    "np-llada-test-p32": "LLaDA PLL·왼쪽부터 float32 재측정 (보류 집합 20,100쌍)",
    "np-dream-test-p32": "Dream PLL·왼쪽부터 float32 재측정 (보류 집합 20,100쌍)",
    "np-llada-test-ord": "LLaDA 무작위 순서 32개 (보류 집합 6,700쌍)", "np-dream-test-ord": "Dream 무작위 순서 32개 (보류 집합 6,700쌍)",
    "np-critical-test": "핵심 토큰 분석, 보류 집합 (GPU 없음)", "np-orders-test": "순서 표본 분석 (GPU 없음)",
    "np-position-test":"위치 효과 점검, 보류 집합 (GPU 없음)", "np-recommend-test": "권고 규칙 재분석, 보류 집합 (GPU 없음)",
    "np-analyze-slides": "발표용 분석: 점수 vs 모델, 점수 차, 예시 (GPU 없음)",
    "np-llada-r1-bp": "LLaDA 설정 강건성: bos+프롬프트 (보류 집합 6,700쌍)", "np-llada-r1-p": "LLaDA 설정 강건성: 프롬프트 (보류 집합 6,700쌍)",
    "np-dream-r1-ep": "Dream 설정 강건성: eos+프롬프트 (보류 집합 6,700쌍)", "np-dream-r1-bp": "Dream 설정 강건성: bos+프롬프트 (보류 집합 6,700쌍)",
    "np-llada-r1-bp-c32": "LLaDA 설정 강건성: bos+프롬프트, 자신 있는 것부터 float32", "np-llada-r1-p-c32": "LLaDA 설정 강건성: 프롬프트, 자신 있는 것부터 float32",
    "np-dream-r1-ep-c32": "Dream 설정 강건성: eos+프롬프트, 자신 있는 것부터 float32", "np-dream-r1-bp-c32": "Dream 설정 강건성: bos+프롬프트, 자신 있는 것부터 float32",
    "np-robust-cpu": "강건성 분석: 전체 쌍, 여러 위치 쌍, 라벨 (GPU 없음)",
}
STATE = {"COMPLETED": "완료", "RUNNING": "실행 중", "PENDING": "대기", "FAILED": "실패", "TIMEOUT": "시간 초과"}


def gpu_model(node):
    return "A100 80GB" if node.startswith("A100") else "H100 80GB" if "H100" in node else "-"


def hm(seconds):
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}"


def main():
    out = subprocess.run(["sacct", "-u", os.environ.get("USER", ""), "-S", "2026-11-16", "-X", "-P", "-n", "-o",
                          "jobid,jobname%40,nodelist,alloctres,start,elapsedraw,state"], capture_output=True, text=True).stdout
    rows, total, by_day = [], {}, {}
    for line in out.splitlines():
        job, name, node, tres, start, sec, state = line.split("|")
        if not name.startswith("np-"):
            continue
        state = state.split()[0]
        m = re.search(r"gres/gpu=(\d+)", tres)
        gpus, sec = int(m.group(1)) if m else 0, int(sec or 0)
        gpu = gpu_model(node) if gpus else "-"
        if gpus:
            total[gpu] = total.get(gpu, 0) + gpus * sec
            by_day.setdefault(start[:10], {}).setdefault(gpu, 0)
            by_day[start[:10]][gpu] += gpus * sec
        cancelled = state.startswith("CANCELLED")
        rows.append((start[:10] if start[:1].isdigit() else "-", job, WHAT.get(name, name), gpu, gpus, node if node != "None assigned" else "-",
                     hm(sec), f"{gpus * sec / 3600:.2f}" if gpus else "-", "취소" if cancelled else STATE.get(state, state)))
    lines = ["# GPU 사용 기록", "",
             f"{time.strftime('%Y-%m-%d %H:%M %Z')} 기준. `scripts/gpu_usage.py`가 Slurm 기록(`sacct`)에서 만든 파일이다. 직접 고치지 말고 스크립트를 다시 돌린다.", "",
             "GPU시간은 GPU 개수 × 실행 시간이다. 모든 작업은 GPU를 1개씩 썼다. 실행 중인 작업은 지금까지 쓴 시간이다.", "",
             "## 합계", "", "| GPU | GPU시간 |", "| --- | --- |"]
    lines += [f"| {g} | {s / 3600:.1f} |" for g, s in sorted(total.items())]
    lines += [f"| 합계 | {sum(total.values()) / 3600:.1f} |", "", "## 날짜별", "", "| 날짜 | A100 80GB | H100 80GB | 합계 |", "| --- | --- | --- | --- |"]
    for day, d in sorted(by_day.items()):
        lines.append(f"| {day} | {d.get('A100 80GB', 0) / 3600:.1f} | {d.get('H100 80GB', 0) / 3600:.1f} | {sum(d.values()) / 3600:.1f} |")
    lines += ["", "## 작업별", "", "| 날짜 | 작업 번호 | 내용 | GPU | 개수 | 노드 | 실행 시간 (시:분) | GPU시간 | 상태 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    with open(os.path.join(ROOT, "gpu_usage.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
