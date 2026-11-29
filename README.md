# ChartModel With Server

Decoder-only Transformer로 미국 주식의 **1시간봉 종가 변화(로그 수익률)** 를 예측하고, 결과를 Django 웹 대시보드에 보여주는 프로젝트입니다.

> **상태 요약**: P0~P5, 2차 개선(R1 버그·보안, R2 학습 품질, R3 속도), 3차 구조 변경(인과 모델·dense loss·종목/시간 임베딩) 이후 **실데이터로 학습한 적이 없습니다.** 합성 데이터 테스트만 통과한 상태이며, 예측 성능은 검증되지 않았습니다. 수정 이전의 `.pth` 체크포인트는 호환되지 않습니다(아래 "한계" 참고).

## 데이터 흐름

```
yfinance ──► data/raw/<SYM>_1h_*.csv  (원본 OHLCV)
                   │
                   ▼  data/features.py  build_feature_frame()   ← 학습/평가/예측/웹앱 공용
        지표 재계산 → 정상(stationary) 피처 → warm-up 49행 제거
                   │
                   ▼  model/evaluate.py  시간순 분할 (train/val/test, purge gap ≥ max(future_offset))
        train 구간으로만 스케일러(피처 z-score, horizon별 타깃 std) 적합
                   │
                   ▼  model/train.py     window_size 봉 (+ 종목, 시간 피처) → 인과 TransformerModel
                                         → 모든 위치 t에서 k=1..max(offset) 로그수익률 (학습: dense loss)
        model/trained/<name>.pth   (가중치 + config + 피처 목록 + 스케일러 + 종목 vocab, format v3)
                   │
        ┌──────────┴───────────┐
        ▼                      ▼
 model/evaluate.py       model/predict.py / web_app (Celery)
 지표 + 기준선(persistence,   최신 window → 미래 종가 → DB(StockData, is_predicted=True)
 drift) → runs/metrics.jsonl             └► Django 대시보드(view/)
```

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `model/config/config.py` | `ModelConfig`(모든 하이퍼파라미터, 필드별 주석) + `load_config()` |
| `model/transformer.py` | Decoder-only Transformer (RoPE) |
| `model/train.py` | 학습 CLI + `load_data`, `train_model` |
| `model/evaluate.py` | 시간순 분할, 기준선, offset별 지표, JSONL 로그, 체크포인트 평가 CLI |
| `model/checkpoint.py` | 체크포인트 저장/로드 (구형 형식은 명확한 오류로 거부) |
| `model/predict.py` | 최신 window로 미래 종가 예측 |
| `data/features.py`, `trading_calendar.py` | 공용 전처리, 미국 정규장 캘린더 |
| `data/fetch_data.py`, `preprocess.py` | 데이터 수집, 전처리 CLI |
| `web_app/` | Django + Celery 서빙 (`domain`, `services`, `repositories`, `view`) |
| `configs/` | 실험용 설정 파일 예시 |
| `tests/` | pytest (합성 데이터, CPU) |
| `scripts/test.ps1`, `scripts/test.sh` | 전체 테스트(pytest + Django) 실행 |

핵심 설계(타깃/스케일러/서빙 스키마)는 아래 "설계 메모"에 정리했습니다. `main.py`는 자리표시 스텁이며 진입점이 아닙니다.

## 환경 설정

Python 3.11+ 와 [uv](https://docs.astral.sh/uv/)를 사용합니다. 의존성은 `pyproject.toml` 한 곳에서만 관리합니다(`requirements.txt` 없음).

```bash
uv sync --extra web --extra dev      # 코어 + Django/Celery + pytest
# 코어만: uv sync     /  노트북 도구까지: --extra notebook
```

- 코어: numpy, pandas, torch, tensorboard, yfinance (Alpaca 수집은 `requests`만 사용, yfinance가 이미 의존). `web`: django, celery, django-celery-results. `dev`: pytest.
- `pyproject.toml`의 torch는 CUDA 13.0(`cu130`) 인덱스로 고정되어 있습니다. CUDA가 없는 환경에서도 CPU로 동작하지만 휠이 큽니다. 다른 CUDA/CPU 빌드가 필요하면 `[[tool.uv.index]]`/`[tool.uv.sources]`를 바꾸세요.
- 최소 버전은 테스트에 사용한 버전입니다(torch 2.9.0, numpy 2.3.4, pandas 2.3.3, Django 5.2.8, Celery 5.5.3, pytest 9.x).

## 설정(Config)

기본값은 `ModelConfig`(`model/config/config.py`)에 있고, 각 필드에 설명 주석이 있습니다. 실험별 값은 **코드를 고치지 않고** 다음 순서로 덮어씁니다.

`코드 기본값` < `설정 파일(.toml / .json)` < `CLI 플래그 / --set`

```bash
python -m model.train --data data/raw/AAPL_1h_X.csv --config configs/example.toml --epoch 5 --set learning_rate=0.001
```

- 설정 파일의 키는 `ModelConfig` 필드 이름이며, 오타(알 수 없는 키)는 오류입니다. 예시: `configs/example.toml`.
- 파일 경로를 `--config` 대신 환경변수 `CHARTMODEL_CONFIG`로 줄 수 있습니다. **웹앱은 이 환경변수로 설정을 읽습니다.** (주의: 기본 `epoch`는 최대 100이며 early stopping으로 보통 더 일찍 끝납니다. 더 짧게 하려면 설정 파일로 줄이세요.)
- 테스트는 코드에서 작은 `ModelConfig`를 직접 만들어 쓰므로 기본값에 테스트용 값이 섞이지 않습니다.

주요 기본값(데이터 규모 ~2-7k 학습 윈도에 맞춤, 모두 설정으로 변경 가능):

| 항목 | 기본값 | 이유 |
|---|---|---|
| `dim_model` / `dim_ff` / `num_layers` / `num_heads` | 128 / 256 / 2 / 4 | 이전 512/1024/3층(~6.3M)은 샘플 수 대비 과대. 현재 약 0.3M 파라미터 |
| `dropout` | 0.2 | 작고 노이즈 많은 데이터 |
| `learning_rate` / `min_learning_rate` | 3e-4 / 1e-5 | 이전 1.5e-3은 작은 Transformer에 큼. 최저값은 cosine 끝 |
| `lr_schedule`, `warmup_ratio` | `cosine`, 0.05 | optimizer step 단위 선형 warmup → cosine. `plateau`(val 목표 지표 기준), `constant`도 가능 |
| `weight_decay` | 0.05 | AdamW. 가중치 행렬만 적용, norm·bias·embedding 제외 |
| `grad_clip` | 1.0 | 유지 |
| `early_stopping_patience` / `early_stopping_min_delta` | 10 / 0.0 | val 목표 지표가 10 epoch 개선 없으면 중단(0 = 끔) |
| `num_seeds` / `walk_forward_folds` | 1 / 1 | 늘리면 seed·fold별 결과와 평균±표준편차를 로그에 기록 |
| `amp` | false | bf16 autocast(CUDA용). 실학습 검증 전이라 기본 끔 |
| `preload_to_device` | true | 데이터를 device 텐서로 한 번 올리고 인덱스로 윈도 슬라이싱. false면 torch DataLoader |
| `debug_checks` | false | forward마다 NaN/Inf 검사(동기화 발생, 디버깅용) |
| `dense_loss` / `min_context` / `dense_weighting` | true / 16 / `uniform` | 윈도의 모든 위치 t에서 손실 계산. 문맥이 16봉 미만인 앞쪽 위치는 제외(마지막 위치는 항상 포함), `linear`면 뒤쪽 위치 가중 |
| `patch_len` | 1 | 1 = 봉마다 토큰(인과 Conv1d k=3). >1이면 봉 `patch_len`개를 한 토큰으로 묶음(`window_size`의 약수여야 함) |
| `use_symbol_embedding` / `symbol_vocab` / `symbol_dropout` | true / None / 0.1 | 종목 임베딩. vocab은 `fit()`이 학습 종목(파일명 앞부분)으로 채워 체크포인트에 저장, 미등록 종목은 UNK(0). 학습 중 10%를 UNK로 바꿔 UNK 벡터도 학습 |
| `use_time_features` / `calendar_timezone` | true / `America/New_York` | 시각(현지 시, 1h 미국 주식이면 세션 봉 번호 9~15)·요일 임베딩 + 직전 봉과의 간격 `log1p(시간)`(야간·주말·휴장) |

## 테스트

모든 테스트는 CPU, 합성 데이터, 네트워크 없이 동작하며 전체가 약 10초 안팎입니다. 실데이터 학습은 하지 않습니다.

```bash
# 저장소 루트에서
uv run --extra web --extra dev python -m pytest        # tests/ (설정, 피처, 분할/지표, 체크포인트, 학습 스텝, 엔드투엔드 스모크)
cd web_app && uv run --extra web --extra dev python manage.py test   # Django 테스트 (임시 in-memory DB)

# 위 둘을 한 번에
powershell -File scripts/test.ps1        # Windows
sh scripts/test.sh                       # POSIX (활성화된 환경 필요)
```

- `tests/test_pipeline_smoke.py`: 합성 CSV → 전처리 → 학습 → 체크포인트 저장 → 로드 → 평가 → 예측 전체 경로.
- `tests/test_causal_arch.py`: 인과성(conv 포함, t+1 이후 입력을 바꿔도 t 이하 출력 불변, 패치 모드 포함), dense 타깃 마스크(분할 끝 너머 제외, min_context), 마지막 위치 = 기존 추론 의미, 종목 UNK, NYSE 캘린더(야간·주말·추수감사절)에서 시간 피처, 체크포인트 v3 왕복·v2 거부, dense loss 학습 1 epoch.
- `tests/test_training_quality.py`: early stopping·best 가중치 저장, warmup/cosine lr 값, weight decay 그룹, SDPA와 이전 attention의 수치 동일성, device 로더 = DataLoader, AMP 1 step, 다중 seed·walk-forward 집계.
- Django 테스트: 차트 조회가 오늘 봉과 미래 예측 행을 포함하는지, `ModelStatus`(FK·`last_trained`·skill score), 환경변수 설정, 웹 학습 경로(`fit` 재사용).
- `manage.py test`는 환경변수 없이도 실행됩니다(테스트 실행 시에만 개발용 기본 키·브로커 사용).
- 느린 테스트는 `@pytest.mark.slow`로 표시하고 `-m "not slow"`로 제외할 수 있습니다(현재 해당 테스트 없음).

## Alpaca 장기 1h 데이터 수집 (선택, 2016~현재)

yfinance 1h는 최근 730일만 제공하므로 `data/fetch_alpaca.py`(Alpaca Market Data REST)를 별도 소스로 둡니다. 웹앱의 실시간 갱신과 `model.predict`는 그대로 yfinance를 씁니다(전환은 미구현).

```bash
cp .env.example .env     # ALPACA_API_KEY / ALPACA_SECRET_KEY 입력 (.env는 git 무시)
python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today --out data/alpaca
```

- 키 발급: alpaca.markets 가입 → Paper Trading 계정 → API Keys 생성(무료, 입금 불필요). 환경변수가 `.env`보다 우선합니다(다른 위치의 파일은 `--env-file PATH`). 키는 출력·로그·예외 메시지에 넣지 않습니다.
- 봉 정의: 기본 `--timeframe 1h`는 30분봉을 받아 **09:30 ET 기준 정규장 1시간봉**으로 다시 묶습니다(09:30-10:30 … 14:30-15:30, 15:30-16:00 반봉 → 하루 7봉; 13:00 조기 폐장일은 4봉, 마지막은 12:30-13:00). open=첫 값, high=최대, low=최소, close=마지막, volume=합. yfinance 1h 봉과 같은 구간입니다. `--timeframe 1Hour`는 Alpaca 원본 정시 정렬 봉(09:00 봉 = 09:30-10:00 내용)이며 파일 태그가 `1hclock`이라 섞이지 않습니다.
- 라벨: `Date`는 봉 시작 시각을 UTC로 바꿔 **시 단위로 내린** naive 문자열입니다(09:30 ET 봉 → 13:00 UTC(서머타임)/14:00 UTC). 기존 yfinance CSV·`data/trading_calendar.py`와 같은 규칙이라 하류 코드가 두 출처를 똑같이 다룹니다.
- 출력: `{out}/{SYMBOL}_1h_alpaca_{start}_{end}.csv` (`--end`는 포함 날짜, `today` 가능). 컬럼은 `fetch_data.py`와 동일합니다(OHLCV + 지표; 로더는 OHLCV만 읽음). `data/alpaca/`는 git 무시 대상입니다.
- 옵션: `--feed sip|iex`(기본 `sip` = 전체 체결 통합 테이프. 무료 플랜도 15분 이전 SIP 과거 데이터 허용. `iex`는 2016년 데이터가 없고 거래량이 작음), `--adjustment all|split|dividend|raw`(기본 `all`), `--include-extended`(`1Hour`에서만 프리/애프터 유지), `--refresh`(=`--no-resume`, 전체 재수집).
- 동작: 연 단위로 나눠 `next_page_token`으로 페이지를 이어 받고, 429/5xx는 지수 백오프(`Retry-After` 우선, 최대 6회). SIP 요청이 최근 15분 때문에 HTTP 403이면 끝 시각을 지금-16분으로 줄여 한 번 다시 요청합니다. 이어받기: 같은 심볼·시작일 파일이 있으면 그 파일의 **마지막 거래일 전체를 버리고** 그날 00:00 ET부터 다시 받아 합친 뒤 새 end 이름으로 저장하고 이전 파일은 지웁니다(장중에 받아 덜 찬 날을 바로잡음).
- 주의(한계):
  - `adjustment=all`은 받은 시점 기준 분할+배당 보정입니다. 이어받기 이후 새 분할/배당이 생기면 과거 구간과 가격 기준이 어긋나므로 **분할·배당 뒤에는 `--refresh`로 전체를 다시 받으세요**(TQQQ처럼 분할이 잦은 종목 특히).
  - yfinance 1h CSV는 배당 보정이 없고 받은 시점의 분할 기준입니다. 그래서 `all` 파일과는 배당 몫(AAPL 약 0.44%)이나 이후 분할 배수(TQQQ 2025-11 2:1 → 2배)만큼 가격이 다릅니다. `--adjustment split`으로 받아 같은 기간을 비교하면 봉 내용이 거의 같습니다(close 차이 중앙값 0%).
  - 조기 폐장일 마지막 12:30-13:00 반봉은 Alpaca 파일에만 있습니다(기존 yfinance CSV에는 이 봉이 빠져 있음).
  - 조기 폐장일 규칙(7/3·12/24 월~목, 추수감사절 다음 날)은 모듈 안에 들어 있습니다. 이 밖의 임시 단축 거래는 반영되지 않습니다.

## 학습 / 평가 / 예측 (명령 예시)

```bash
# 1) 데이터 수집 (data/raw/ 아래 CSV)
python -m data.fetch_data --ticker AAPL --resolution 1h

# 2) 학습: 종목 CSV 1개 이상 (종목별 시간순 분할). 체크포인트는 --out 또는 model/trained/<첫 CSV 이름>.pth
python -m model.train --data data/raw/AAPL_1h_<기간>.csv data/raw/GOOGL_1h_<기간>.csv --config configs/example.toml

# 3) 저장된 체크포인트 평가 (스케일러는 체크포인트 것을 그대로 사용, 재적합하지 않음)
python -m model.evaluate --checkpoint model/trained/AAPL_1h_<기간>.pth --data data/raw/AAPL_1h_<기간>.csv --split test

# 4) 최신 시세로 예측 (yfinance 접속 필요)
python -m model.predict --ticker AAPL
```

(위 명령은 문서용이며 이 저장소 정리 작업에서는 실행하지 않았습니다.)

### 학습 방식

- 학습 진입점은 `model.train.fit()` 하나이며 CLI(`model.train main`)와 웹앱(`services.controller.train_model`)이 같이 씁니다.
- 매 epoch 끝에 **학습 목표와 같은 지표**(정규화 로그수익률 MSE, `evaluate_objective`)를 validation에서 계산합니다. 이 값이 가장 낮은 가중치를 보관하고, `early_stopping_patience` epoch 동안 개선이 없으면 멈춥니다.
- 학습이 끝나면 best 가중치를 되돌린 뒤 **test를 정확히 한 번** 평가하고, best 모델을 체크포인트로 저장합니다.
- `num_seeds > 1`이면 seed `seed, seed+1, ...`로, `walk_forward_folds > 1`이면 확장 창 fold(마지막 fold가 전체 데이터, 앞 fold는 test 크기만큼씩 뒤를 잘라 냄, 시간순 분할만 가능)로 반복합니다. 저장되는 체크포인트는 마지막 fold에서 val 목표 지표가 가장 낮은 seed입니다.

### 지표와 로그

- 학습 종료 시와 `model.evaluate` 실행 시마다 `runs/metrics.jsonl`에 **한 줄(JSON) 추가**됩니다(학습 기록의 `extra`에 `best_epoch`, `best_val_loss`, `epochs_run`, `stopped_early`; 다중 실행이면 `seed`, `fold`도). 다중 실행이면 마지막에 `record_type: "multi_run_summary"` 한 줄이 더 붙고, `aggregate`/`per_offset`의 각 지표가 `{mean, std, n}`입니다(경로는 `metrics_log_path`, `--log-path ""`로 끔). 기록: git 커밋, config, split, 체크포인트 경로, offset별 MSE/MAE/방향 정확도, 기준선 대비 skill score.
- 기준선: persistence(변화 없음), drift, always-up, 다수 클래스. 의미 있는 모델이라면 persistence skill score가 0보다 커야 합니다.
- TensorBoard 로그는 `logs/seed_<seed>/window_<window>/`(`--no-tensorboard`로 끔). `tensorboard --logdir logs`.
- `runs/`, `logs/`, `data/raw/`, `model/trained/`는 git에서 제외됩니다.

## 웹 앱 (Django + Celery + 브로커)

```bash
uv sync --extra web
cd web_app
export DJANGO_DEBUG=1               # 로컬 개발. PowerShell: $env:DJANGO_DEBUG = '1'
python manage.py migrate            # web_app/db.sqlite3 생성 (git 미추적)
python manage.py runserver          # 대시보드 http://127.0.0.1:8000/

# 별도 터미널: 브로커가 떠 있어야 합니다 (DEBUG일 때 기본 RabbitMQ amqp://guest:guest@localhost:5672//)
#   다른 브로커는 환경변수 CELERY_BROKER_URL (예: redis://localhost:6379/0, redis 패키지 필요)
celery -A web_app worker -l info -P solo    # Windows는 -P solo 권장
```

**환경변수** (`web_app/.env.example` 참고, 실제 값은 커밋 금지. 이 프로젝트는 `.env` 파일을 자동으로 읽지 않습니다):

| 변수 | 설명 |
|---|---|
| `DJANGO_SECRET_KEY` | 필수(DEBUG가 아니면 없을 때 시작 시 `ImproperlyConfigured`). DEBUG 또는 `manage.py test`에서만 개발용 기본 키 사용 |
| `DJANGO_DEBUG` | `1/true/yes/on`이면 DEBUG. 기본은 꺼짐 |
| `DJANGO_ALLOWED_HOSTS` | 쉼표로 구분한 호스트. DEBUG이고 비어 있으면 localhost만 허용 |
| `CELERY_BROKER_URL` | DEBUG가 아니면 필수 |

> **보안**: 예전에 `settings.py`에 하드코딩되어 커밋된 `SECRET_KEY`는 git 기록에 남아 있으므로 **유출된 것으로 간주**해야 합니다. 그 키를 쓴 배포가 있었다면 새 키로 교체하세요(세션·서명 토큰이 무효화됩니다).

- 종목 학습 요청: `python manage.py shell` → `from services.tasks import train_on_request; train_on_request.delay('AAPL')` (학습 후 해당 종목만 `predict_for_symbol` 작업으로 예측).
- 전 종목 예측 갱신: `update_models.delay()`. **주기 실행(Celery beat) 설정은 아직 없어** "매 시간 자동 갱신"은 구현되지 않았습니다.
- 웹 화면에는 학습 요청 UI가 없고, 이미 DB에 있는 종목만 차트로 보여줍니다. 차트 조회는 aware datetime 하한(현재 - `window_size`일)만 두고 **상한이 없어** 오늘 봉과 모든 미래 예측 행이 보입니다.
- 학습이 끝나면 `ModelStatus`(종목 FK, `last_trained`, `skill_score` = test persistence skill score, `metrics` JSON, `model_path`)에 한 줄이 추가됩니다. 이전의 2% 오차 "accuracy"는 없앴습니다(migration `0005`, 기존 행은 `model_name`으로 종목에 연결).
- 체크포인트 위치: `web_app/model/trained/<SYMBOL>_model.pth` (또는 `<SYMBOL>_model_<태그>.pth`, 수정 시각이 가장 최신인 것 사용).
- **`web_app/db.sqlite3`는 더 이상 git에서 추적하지 않습니다.** 소유자 체크아웃(`C:/Users/never/GitHub/...`)에 이 브랜치를 merge하면 추적 해제된 파일이 작업 트리에서 삭제될 수 있으므로, **merge 전에 `db.sqlite3`를 반드시 백업**하세요(merge 후 복원 또는 `migrate`로 재생성).

## 설계 메모 (현재 상태)

- **입력**: 원 가격 대신 로그 수익률/비율 피처(`log_ret`, `open/close-1`, `sma/close-1`, `rsi/100-0.5` 등). 피처 목록과 순서는 `ModelConfig.feature_cols` 한 곳입니다. 지표는 OHLCV에서 다시 계산하고 warm-up 49행(`sma_50` 기준)은 버립니다.
- **스케일러**: 피처 z-score와 타깃 표준편차를 **train 구간 행에만** 적합합니다(전 종목 합산).
- **타깃**: `log(close_{t+k}/close_t) / train_std_k` (k=1..max(future_offset)), 출력층은 선형. 0이 곧 "변화 없음"이며 평가 시 `exp(out*std)`로 가격 비율로 되돌립니다.
- **분할**: 종목별 시간순 `train/val/test = 0.7/0.15/0.15`, 경계에 `max(future_offset)`봉 이상의 purge gap. 윈도우가 분할/종목 경계를 넘지 않습니다.
- **체크포인트(format v3)**: 가중치 + config + 피처 목록 + 스케일러 + 종목 vocab + 구조 플래그(`architecture`)를 한 파일에 저장. 구형(state_dict만 있는) `.pth`와 v2(양방향 attention, 다음 봉을 보던 대칭 Conv1d)는 `IncompatibleCheckpointError`로 거부됩니다. v2 가중치는 텐서 모양은 맞지만 인과 모델에 넣으면 출력이 조용히 달라지므로 임베딩을 끈 채로 불러오지 않고 재학습을 요구합니다.
- **예측 저장**: 실제 봉과 예측 봉을 `(stock, time)` 유일 키로 같은 테이블에 저장(`is_predicted`, `horizon`, `model_version`). 새 예측은 그 종목의 이전 예측을 지우고 다시 쓰며, 실제 봉이 들어오면 예측을 덮어씁니다. 예측 시각은 `data/trading_calendar.py`(주말, NYSE 휴장, 조기 폐장)로 만듭니다.
- **Celery**: `update_models`는 종목별 `try/except`로 실패를 격리하고 종목별 결과 dict를 반환합니다.
- **인과 모델**: attention은 항상 causal(`F.scaled_dot_product_attention(is_causal=True)`, 추가 마스크가 오면 causal 마스크와 합침, 마스크 규약은 True = 가림). 입력 Conv1d(k=3)는 왼쪽만 0으로 채워 위치 t가 t-2..t만 봅니다. 따라서 모든 위치의 출력이 "그 봉에서 낸 예측"이 됩니다.
- **Dense loss**: 학습 시 출력층을 모든 위치에 적용하고, 위치 t의 타깃 `log(close_{t+k}/close_t)/train_std_k`를 분할 배열마다 미리 계산합니다(행별 타깃 + `t+k < 분할 길이` 마스크, 윈도 인덱스로 슬라이싱). 분할 끝을 넘는 타깃은 마스크로 빠지므로 purge gap 너머를 보지 않습니다. 손실 = 마스크·위치 가중 평균 MSE. **val 목표 지표, 평가, 예측은 기존처럼 마지막 위치만** 쓰므로 지표 의미는 같고, train loss(dense)와 val 값은 직접 비교할 수 없습니다.
- **종목·시간 임베딩**: 토큰 임베딩에 종목 벡터, 시각·요일 벡터, 간격 선형 투영을 더합니다. 시간 피처는 봉 시각만으로 계산하며(`data/features.py::calendar_features`, 미리 알 수 있는 값), 분할 배열의 첫 봉은 직전 봉이 없어 그 구간 간격의 중앙값을 씁니다. 추론은 전체 이력에서 계산한 뒤 마지막 윈도를 잘라 첫 봉도 실제 간격을 씁니다. 웹 예측(`tasks.update_symbol_prediction`, `domain.services.predict_price`)은 종목과 봉 시각을 모델에 넘기고, 웹 학습은 해당 종목 하나로 vocab을 만듭니다.
- **속도**: loss는 device 텐서로 누적해 epoch당 한 번만 `.item()`. 합성 데이터 CPU 측정(4 threads, 기본 128/256/2층, window 100, 학습 샘플 1894개, 같은 시점에 번갈아 실행): 3차 변경 전 약 148~154 → 후 약 143~145 samples/s(dropout 0.2, 약 -4%), dropout 0이면 약 275 → 246~256(약 -9%, dense 타깃 gather·임베딩 비용). `patch_len=4`는 약 647 samples/s. 이 CPU에서는 attention dropout(B·H·T·T 난수)이 step 시간을 크게 차지합니다. GPU는 측정하지 않았습니다.

## 한계 / 미검증 사항

- **실데이터 학습/평가 미실시**: 수정 이후 한 번도 학습하지 않았습니다. 성능, 과적합 여부, persistence 기준선 대비 우위는 알 수 없습니다.
- **구형 체크포인트 비호환**: git에 남아 있는 `web_app/model/trained/{AAPL,GOOGL}_model.pth`는 구형(v1) 형식이라 로더가 거부합니다. 재학습이 필요하며, 이 두 파일은 호환성 때문에 아직 추적 상태입니다(`.gitignore`의 신규 `*.pth` 무시 규칙은 이미 추적 중인 파일에 적용되지 않음).
- 캘린더에 없는 임시 휴장, 장전/장후 거래는 반영하지 않습니다. 1시간봉 라벨은 정시로 내린 09:00~15:00 ET입니다.
- 주기적(매시간) 예측 갱신, 웹 UI에서의 학습 요청, 학습의 별도 프로세스 분리는 미구현입니다.
- 새 기본값(모델 크기, lr, weight decay, patience)은 데이터 규모로 정한 값이며 실데이터로 튜닝하지 않았습니다. 3차 구조 변경 기본값(`dense_loss`, `min_context=16`, 종목·시간 임베딩 켬, `symbol_dropout=0.1`, `patch_len=1`)도 실데이터 효과는 검증하지 않았습니다.
- 기본 `epoch=100`과 기본 모델 크기는 실데이터에서 튜닝된 값이 아닙니다.
- 의존성 락(`uv.lock`)은 torch CUDA 13.0 빌드를 가리킵니다.
