<p align="center"><img src="assets/hero.ko.png" alt="상자를 넣으면 알파가 나와요. 합성 영상 4개 중 3개에서 IoU 0.99, 실측." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-338ced?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/tests-18_passing_%2B_1_GPU-00a888?style=flat-square" alt="테스트 18개 통과 + GPU 1개">
  <img src="https://img.shields.io/badge/measured-0.99_IoU_on_3_of_4_clips-e76624?style=flat-square" alt="실측 4개 중 3개에서 IoU 0.99">
</p>

<h1 align="center">🎭 첫 프레임에 상자를 그리면 모든 프레임의 알파 마스크가 나와요.<br>3개 영상은 IoU 0.99, 가림물이 있는 영상은 0.51이에요.</h1>

<h3 align="center">SAM 2.1 비디오 예측을 감싼 작은 도구예요. 영상 + 시간 구간 + 상자 하나 이상을 넣으면 프레임별 알파(.npz, PNG 시퀀스, 매트 MP4)가 나와요.<br>움직임·크기 변화·부분 가림·물체 두 개가 나오는 합성 영상에서 정확한 정답 마스크와 비교해 쟀어요.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>🎯 0.993~0.997</h2><b>이동·크기 변화·물체 두 개 영상의 IoU</b><br><sub>1280x720, 60프레임 평균 · 가장 나쁜 한 프레임도 0.991</sub></td>
<td align="center" width="33%"><h2>💥 0.512</h2><b>기둥이 물체를 가릴 때 IoU</b><br><sub>마스크가 20프레임에 걸쳐 사라지고 돌아오지 않아요</sub></td>
<td align="center" width="33%"><h2>💾 693 MiB</h2><b>SAM 2.1 small의 최대 VRAM</b><br><sub>예약 874 MiB · 다른 프로그램이 쓰던 GPU에서 4~7 fps</sub></td>
</tr></table>

<p align="center"><a href="#-설치">🚀 설치</a> · <a href="#-결과">📊 결과</a> · <a href="#%EF%B8%8F-동작-방식">⚙️ 동작 방식</a> · <a href="#%EF%B8%8F-한계">⚠️ 한계</a> · <a href="README.md">🇬🇧 English</a></p>

<p align="center"><img src="assets/results.ko.png" alt="합성 영상 4개의 프레임별 IoU. 3개는 1.0 근처, 가림 영상은 41프레임에 0으로 떨어져요" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="초록 선이 정답, 주황색이 SAM 2.1 마스크예요. 가림 영상에서는 물체를 놓쳐요" width="70%"></p>

## 🙋 처음이라면

영상 편집에서는 사람이나 물체를 모든 프레임에서 오려 내야 할 때가 많아요. 누군가 뒤에 제목을 넣거나, 물체가 글씨 앞을 지나가게 할 때요. 이 윤곽을 프레임마다 손으로 그리는 걸 로토스코핑이라고 하는데 몇 시간이 걸려요. `sam2-box-track`은 첫 프레임에서 물체 둘레에 사각형 하나만 그리면 돼요. 그러면 SAM 2.1이라는 AI 모델이 클립 끝까지 물체를 따라가면서 프레임마다 "매트"를 만들어요. 흰색이 "여기가 물체"를 뜻하는 흑백 그림이에요. 영상 편집자와 VFX 작가에게 맞아요. 대표 숫자 "IoU 0.99"는 AI가 오린 모양이 진짜 모양과 얼마나 겹치는지를 0~1로 나타낸 점수예요. 1.0이 완벽한 일치예요. 깨끗하고 단순한 물체에서는 거의 완벽하게 되고, 물체 앞으로 뭔가 지나가면 실패해요. 이 README는 그 실패도 숨기지 않고 보여 줘요.

### 📖 용어 풀이

- **SAM 2 / SAM 2.1**: "Segment Anything Model 2"로, 사진이나 영상 속 어떤 물체든 윤곽을 따 주는 Meta의 무료 AI 모델이에요.
- **상자(box) / 프롬프트**: AI에게 무엇을 따라갈지 알려 주려고 물체 둘레에 그리는 사각형이에요. 여기서 상자는 화면에 대한 비율(0~1)로 줘요.
- **알파 / 매트**: 점마다 물체가 얼마나 있는지(0~1) 나타낸 그림이에요. 편집기에서 오려 내는 용도로 써요.
- **로토스코핑 / 합성**: 프레임마다 손으로 윤곽을 그리는 일, 그리고 여러 그림 층을 하나로 합치는 일이에요.
- **마스크**: 어떤 점이 물체에 속하는지 표시한 모양이에요.
- **IoU(교집합 나누기 합집합)**: 두 모양이 겹치는 넓이를, 둘이 합쳐 덮는 전체 넓이로 나눈 값이에요. 1.0이면 똑같고, 0이면 전혀 안 겹쳐요.
- **정답(ground truth) / 합성 영상**: 시험 영상을 코드로 그려서 정확히 알고 있는 정답이에요.
- **가림(occlusion) / 가리는 물체**: 물체 앞을 무언가 지나가서 물체가 안 보이는 일이에요.
- **전파(propagate)**: 프롬프트를 준 프레임에서 앞뒤로 물체를 클립 전체에 퍼뜨리는 일이에요.
- **구멍 메우기**: 마스크 안의 빈틈을 채우는 거예요. 예를 들어 AI가 따로 취급한 스카프예요.
- **체크포인트 / 가중치**: 훈련된 AI 모델을 담은 파일이에요. 들어 있지 않아서 직접 내려받아야 해요.
- **GPU / VRAM / CUDA / fp16 / 디바이스**: 그래픽카드, 그 메모리, 파이썬이 그래픽카드를 쓰게 해 주는 기술, 정밀도를 낮춰 더 빠르게 계산하는 방식, 그리고 어떤 프로세서가 일하는지예요.
- **PyTorch / torch**: AI 모델이 돌아가는 무료 파이썬 라이브러리예요.
- **ffmpeg / H.264 / MP4 / PNG 시퀀스**: 무료 영상 도구, 흔한 영상 압축 방식, 영상 파일 형식, 번호 붙은 그림 폴더예요.
- **.npz / float16 / float32**: 숫자 배열을 저장하는 파일, 그리고 소수를 저장하는 두 방식(작은 것, 큰 것)이에요.
- **fps / MiB / GiB**: 초당 그림 수, 그리고 데이터 크기 단위예요(1 MiB는 약 100만 바이트).
- **센서 노이즈 / 시그마**: 카메라를 흉내 내려고 시험 영상에 더한 무작위 잡티예요. 시그마는 그 세기예요.
- **중앙값 / 워밍업**: 여러 번 실행한 값의 가운데 값, 그리고 결과에 넣지 않는 연습 실행이에요.
- **CLI / 환경 변수**: 명령을 입력해서 쓰는 프로그램, 그리고 시스템이 저장한 설정(여기서는 체크포인트 위치)이에요.
- **pip / pytest**: 파이썬 설치 도구, 그리고 자동 검사 실행 도구예요.

## 전후 비교

<p align="center"><img src="assets/before-after.ko.png" alt="적용 전과 후 비교" width="100%"></p>

왼쪽은 20번째 프레임에 0번 프레임에서 그린 상자(흰색)만 있는 모습이에요. 오른쪽은 같은 프레임에 실제 SAM 2.1 마스크(주황)와 정답 윤곽(초록)을 얹은 것으로, 저장소의 `assets/demo.gif`에서 가져왔어요. `python analysis/before_after.py`로 만들었고, 이 PC는 CPU뿐이라 SAM 2.1 가중치는 다시 돌리지 않았어요.

## 🤔 왜 만들었나요

사람 뒤에 글자를 넣거나, 글자 앞을 물체가 지나가게 하려면 키프레임 로토스코핑 대신 깔끔한 프레임별 알파가 필요해요. 어려운 부분은 SAM 2.1이 하고, 이 저장소는 제가 편집에 쓰던 연결 코드예요. 영상에서 시간 구간을 잘라 첫 프레임에 물체마다 상자를 주고, 앞뒤로 전파하고, 물체를 합치고, 안쪽 구멍을 메워서 편집기나 합성 프로그램이 읽는 형태로 저장해요. 정답을 아는 합성 벤치마크도 들어 있어서, 실제 영상에 쓰기 전에 어디서 잘 되고 어디서 깨지는지 볼 수 있어요.

| 구성 | 하는 일 |
|---|---|
| `track` / `track_frames` | ffmpeg로 구간을 디코딩하고 SAM 2.1 비디오 예측기를 돌려 `N x H x W` 알파를 돌려줘요 |
| `parse_box`, `frame_span` | `x0,y0,x1,y1`(화면 비율) 검증, 초 → (첫 프레임, 프레임 수) |
| `fill_holes` | 안쪽 구멍(SAM이 다른 물체로 본 목도리·끈)을 메워요. 바깥 윤곽은 그대로예요 |
| `save_npz`, `export_png`, `export_matte_mp4` | `.npz`(float16 알파 + fps), 프레임별 8비트 PNG, 회색조 H.264 매트 |
| `synth.make_scene` | 정확한 마스크가 있는 벤치마크 영상(moving, scaling, occlusion, two) |

## 🚀 설치

<p align="center"><img src="assets/terminal.gif" alt="합성 영상 만들기, 상자 두 개로 추적, PNG·매트 MP4 쓰기, pytest 통과" width="88%"></p>

```sh
git clone https://github.com/Cray5TP/sam2-box-track
cd sam2-box-track
pip install -r requirements.txt            # numpy + opencv-python (ffmpeg가 PATH에 있어야 해요)
pip install torch                          # 그다음 SAM 2: https://github.com/facebookresearch/sam2#installation
# 체크포인트는 직접 받아요 (Apache-2.0, 포함 안 함): https://github.com/facebookresearch/sam2#download-checkpoints
export SAM2_CKPT=/path/to/sam2.1_hiera_small.pt     # 또는 --ckpt, 공식 파일 이름을 그대로 두세요
```

```sh
# 29.2초부터 2.0초, 물체 두 개. 상자는 화면 비율 x0,y0,x1,y1
python -m sam2_box_track.track clip.mp4 29.2 2.0 out.npz --box 0.22,0.02,0.52,0.92 --box 0.52,0.08,0.80,0.92 \
       --png frames/ --matte matte.mp4
```

```python
from sam2_box_track import load_predictor, read_frames, track_frames, fill_holes, load_npz

pred, dev = load_predictor("sam2.1_hiera_small.pt")           # 한 번 불러서 여러 영상에 재사용해요
frames = read_frames("clip.mp4", start=29.2, dur=2.0, size=(1280, 720), fps=30)
alpha = fill_holes(track_frames(frames, [(0.22, 0.02, 0.52, 0.92)], pred, dev))   # N x H x W, 0..1
alpha, fps = load_npz("out.npz")                              # CLI가 쓴 파일을 읽을 수도 있어요
```

`--device cpu`(또는 `SAM2_DEVICE=cpu`)도 되지만 느려요. `--size`는 작업 해상도(기본 1280x720, 비율 유지 후 잘라냄)이고 마스크도 그 크기로 나와요.

## 📊 결과

숫자는 모두 `python analysis/bench.py`([analysis/results.json](analysis/results.json))와 `python analysis/profile_stages.py`([analysis/profile.json](analysis/profile.json))에서 나왔어요. 영상은 **합성**이에요. 부드러운 질감 배경에 센서 노이즈(시그마 3)와 줄무늬 도형이고 클립당 60프레임이라 매 프레임의 정답 마스크가 정확해요.

| 영상 | 상황 | 평균 IoU (1280x720) | 최악 프레임 | 평균 IoU (640x360) |
|---|---|--:|--:|--:|
| moving | 타원이 한 바퀴 돌며 화면을 가로질러요 | 0.997 | 0.995 | 0.996 |
| scaling | 회전한 상자가 1.9배로 커졌다 돌아와요 | 0.996 | 0.994 | 0.995 |
| occlusion | 삼각형이 좁은 기둥 뒤를 지나가요 (가려진 픽셀은 정답에서 뺐어요) | **0.512** | **0.000** | 0.509 |
| two | 타원과 삼각형이 교차해요. 상자 두 개, 마스크는 합쳐요 | 0.993 | 0.991 | 0.986 |

IoU는 `alpha > 0.5`와 정답 마스크로 계산했어요. 상자는 첫 프레임의 정확한 외접 상자이고, 물체마다 상자 위쪽 안에 양성 점도 하나 줘요.

**숫자 읽는 법.** IoU는 1.0이 완벽한 일치예요. 약 0.9 이상이면 대부분의 편집자가 손대지 않고 받아들일 만한 오려내기고, 약 0.5 아래면 마스크가 틀려서 다시 해야 해요(가림 클립은 평균 0.512이고 41번째 프레임부터 0이에요). "최악 프레임" 열은 평균만큼 중요해요. 나쁜 프레임 하나가 최종 영상에서 깜박이기 때문이에요. 초당 프레임 수는 높을수록 빠른데, 여기서는 바쁘고 공유된 그래픽카드에서 쟀으니 최소치예요. VRAM은 필요한 그래픽카드 메모리예요. 약 0.7 GiB면 대부분의 카드에 충분히 작아요.

<table><tr>
<td width="50%"><img src="assets/iou_bars.ko.png" alt="그림 1 해상도별 평균 IoU"><br><sub><b>그림 1</b> 영상별 평균 IoU. 640x360에서 1280x720으로 바뀌어도 차이는 최대 0.007이에요.</sub></td>
<td width="50%"><img src="assets/speed.ko.png" alt="그림 2 영상당 시간과 fps"><br><sub><b>그림 2</b> 60프레임 영상당 시간(1280x720). 다른 프로그램이 쓰던 GPU에서 전파만 4.1~7.0 fps예요. 속도 주장이 아니라 하한이에요.</sub></td>
</tr><tr>
<td><img src="assets/worst.png" alt="그림 3 영상별 최악 프레임"><br><sub><b>그림 3</b> 영상별 최악 프레임(초록 = 정답, 주황 = 마스크). 가림 영상에서는 물체가 다시 완전히 보이는데 마스크가 없어요.</sub></td>
<td><img src="assets/results.ko.png" alt="그림 4 프레임별 IoU"><br><sub><b>그림 4</b> 프레임별 IoU(1280x720). 가림 영상 IoU는 22프레임부터 떨어지기 시작해 41프레임부터 0이에요.</sub></td>
</tr></table>

숫자가 말하는 것을 꾸미지 않고 적으면 이래요.

- **깨끗한 물체는 거의 완벽해요.** 4개 중 3개는 1280x720에서 모든 프레임이 0.99를 넘어요. 회전, 1.9배 크기 변화, 두 물체 교차를 지나서도요. 다만 흐릿한 배경 위 평평한 고대비 도형이라 쉬운 경우예요.
- **가림에서는 깨지고 회복하지 않아요.** 삼각형이 기둥 뒤로 들어가면 마스크가 줄고(21프레임 0.99, 30프레임 0.53) 41프레임부터 비는데, 물체는 기둥 오른쪽에서 완전히 다시 보여요. 실제 영상에서 사람이 기둥 뒤로 걸어가면 나중 프레임에 상자를 다시 줘야 하고(`at=`), 이 저장소는 놓친 것을 알려 주지 않아요.
- **구멍 메우기는 여기서 아무것도 바꾸지 않았어요**(소수 넷째 자리까지 같음). 합성 도형에는 안쪽 구멍이 없어서, 실제 영상에서 도움이 되는지는 이 결과로 알 수 없어요.
- **품질은 해상도에 거의 영향이 없어요.** SAM 2가 안에서 1024px로 줄여 쓰기 때문이에요.
- **속도는 확정하지 못했어요.** 이 프로세스가 시작하기 전에 이미 다른 프로그램이 GPU를 약 97~100% 쓰고 있었고 12.3 GiB 중 약 11.7 GiB가 차 있었어요. 그래서 끝까지 1.9~4.3 fps(JPEG 쓰기+초기화+전파, 60프레임), 전파만 4.1~7.0 fps는 하한이에요. 비어 있는 카드에서는 훨씬 빠를 텐데, 그건 재지 않았어요.

측정 환경은 PC 한 대예요. RTX 4070 SUPER(12GB, 위처럼 공유), Python 3.12, PyTorch 2.11(CUDA 12.8), OpenCV 5.0, SAM 2.1 `hiera_small`, fp16 autocast, 2026-12-14. fps는 예열 한 번 뒤 3회 중앙값이고 모델은 미리 불러 둔 상태예요.

## ⚙️ 동작 방식

1. `read_frames`가 ffmpeg로 `-ss start -t dur`를 잘라 `fps`로 다시 뽑고 `size`로 비율 유지 후 잘라요.
2. 프레임을 번호 붙은 JPEG로 임시 폴더에 써요(SAM 2의 비디오 입력 형식이고, 끝나면 지워요).
3. 상자마다 `at` 프레임(기본 0)에 `add_new_points_or_box`로 상자와 상자 위쪽 안의 양성 점 하나를 줘요.
4. 예측기가 `at`에서 앞으로, 그다음 뒤로 전파해요. 프레임마다 물체별 로짓의 시그모이드를 `max`로 합쳐요.
5. `fill_holes`가 임계값을 넘긴 윤곽의 안쪽을 메워요(바깥 가장자리와 부드러운 알파 가장자리는 유지). 그다음 저장해요.

```sh
python -m pytest -q tests                  # 테스트 18개, 오프라인, torch/SAM 2 없이 돌아가요. 모델 테스트는 SAM2_CKPT가 없으면 건너뛰어요
SAM2_CKPT=sam2.1_hiera_small.pt python -m pytest -q tests      # 실제 추적 1개 포함 19개 (GPU + sam2 필요)
SAM2_CKPT=sam2.1_hiera_small.pt python analysis/bench.py       # 공유 GPU에서 약 20분, 빈 GPU에서는 훨씬 짧아요
python analysis/profile_stages.py && python analysis/make_demo.py && python assets/src/render.py   # 그림은 playwright 필요
```

## ⚠️ 한계

- **합성 영상만 썼어요.** 실제 영상은 재지 않았어요. 부드러운 배경 위 평평한 도형은 SAM 2에게 쉬운 경우예요. 머리카락, 모션 블러, 얇은 부분, 비슷한 물체, 장면 전환은 다루지 않았어요.
- **가림은 실패예요.** 결과를 보세요. 빈 마스크를 내고 계속 진행하니, 알아채고 나중 프레임에서 다시 지정해야 해요.
- **상자는 사용자가 줘요.** 벤치마크는 정확한 정답 상자를 쓰니, 대충 그린 상자는 이 숫자보다 나빠요.
- **속도와 VRAM은 공유 GPU 한 대 기준**이고 속도는 하한이에요. 모델 크기는 small 하나만 재었어요. tiny·base+·large는 체크포인트 파일 이름으로 고르지만 재지 않았어요.
- **가중치는 넣지 않았어요.** SAM 2.1은 직접 받아요. [CREDITS.md](CREDITS.md)를 보세요. 구멍 메우기는 이 PC의 sam2 빌드가 건너뛴 후처리(컴파일 확장이 import되지 않음)를 대신해요. 완전히 빌드된 sam2에서는 결과가 조금 다를 수 있어요.
- 모든 프레임의 마스크를 float32로 메모리에 두어요(1280x720 x 600프레임이면 약 2GB). 긴 영상은 나눠서 돌리세요.

## ⭐ 도움이 됐다면

저장소에 별을 눌러 주시고, 잘 안 되는 영상이 있으면 이슈를 열어 주세요.

## 📄 라이선스

MIT예요. SAM 2는 Meta의 Apache-2.0이고 포함하지 않았어요. [CREDITS.md](CREDITS.md)를 보세요.
