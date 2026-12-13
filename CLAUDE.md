# 저장소 안내

## P1 포트폴리오 (현재 기준: ver2)

사용자가 운용 중인 P1은 ver2다(2026-12-09 사용자 결정, 이더리움 규칙은 2026-12-11, 비중은 2026-12-12에 바꿈). 규칙의 정본은
claude.ai 아티팩트 "P1 모멘텀 ver2"(https://claude.ai/artifact/9GSxPrAjeDQfTtvKtRC3PV)다.
ver1(TQQQ 40 / 금 30 / 비트코인 20 / SGOV 10)은 아티팩트 "P1 모멘텀"(https://claude.ai/artifact/CrmQKjHtPYW3uYPWetCCiV)과
`claude/backtest` 브랜치의 `portfolio/FINAL_RULES.md`에 비교용으로만 남아 있다.

| 자산 | 비중 | 규칙 | 매도 시 |
|---|---|---|---|
| TQQQ 스위칭 | 40% | 일봉 종가 vs 200일선, 1% 밴드. 위 3일 연속 매수, 아래 2일 연속 매도. 익절(+20/+50/+100/+200%에 남은 TQQQ의 25/25/50/50%) 시 SCHD로 | BOXX |
| 금 (KRX 금현물) | 30% | 원화 금 월말 값 vs 12개월선, 5% 밴드, 2개월 확인 | 원화 머니마켓(MMF 등, 2026-12-12부터) |
| PDBC 원자재 | 20% | DBC 수정종가 월말 값 vs 10개월선, 5% 밴드, 1개월 확인. PDBC 시세(12월 분배락)로 판단하지 않는다 | BOXX |
| 이더리움 (업비트 KRW-ETH) | 10% | 09:00 KST 일봉 종가 vs 30일선, 5% 밴드, 하루 확인(마감 직후 바로 매매) | 원화 현금 |
| BOXX | 0% | TQQQ·PDBC 매도 몫이 기다리는 대기 자산(2026-12-12에 목표 비중 10%를 PDBC로 옮김) | - |

- 매년 마지막 미국 거래일에 40 / 30 / 20 / 10으로 리밸런싱한다.
- PDBC 20%는 처음 편입할 때 3개월에 나눠 산다: 2026-12-31 8%, 2027-01 말 6%, 2027-02 말 6%. 그 사이 매도 신호가
  나면 분할을 멈추고 보유분도 BOXX로 옮긴다.
- 사용자가 다시 바꾸자고 하기 전에는 비트코인을 P1 자산으로 다루지 않는다.
- 신호 알림은 claude.ai 예약 작업 3개가 보낸다: TQQQ(평일 06:05 KST), PDBC·금 월봉(매월 1일 07:43), 이더리움(매일 09:07,
  비트코인 재매수 신호는 참고 한 줄만). 추세 소멸 점검 예약이 하나 더 있다(매년 12월 28일 07:23).
- 추세 소멸 점검(2026-12-13 채택): 매년 연말 리밸런싱 때 1회, ① 연속 휩쏘 TQQQ 20 / 금 3 / PDBC 3 / ETH 7회 이상 또는
  ② 최근 N년 필터 순효과가 TQQQ 5년 QQQ 대비 -50% / 금 10년 -30% / PDBC 10년 -25% / ETH 2년 -50% 이하면 경보.
  첫 경보는 기록만, 같은 자산 2년 연속이면 그 비중 절반을 대기 자산으로. 필터를 끄고 보유로 바꾸지 않는다.
  계산은 `claude/backtest`의 `portfolio/trend_meta_check.py`, 근거는 그 폴더 README의 "추세 소멸" 절.
- 백테스트 코드는 `claude/backtest` 브랜치의 `portfolio/`에 있다. ver2 근거는 그 폴더 `README.md`의 PDBC·ETH 절과
  `eth_test.py`, `eth_lowturn_test.py`, `pdbc_dist_test.py`, `p1v2_no_boxx.py`(BOXX 10 → PDBC 20 비교)다.

## 일기 웹페이지 (GitHub Pages)

GitHub Pages는 `claude/diary-app-p9cjwg` 브랜치의 루트(`/`)를 서비스한다.
일기 웹페이지의 변경은 이 브랜치에 들어가야 웹주소에 반영된다.

| 페이지 | 파일 | 주소 |
|---|---|---|
| 두통일기 | `headache-diary/index.html` | https://kindkirin-art.github.io/kindkirin/headache-diary/ |
| 투자일기 (옛 이름: 추세추종 일기) | `trend-diary/index.html` | https://kindkirin-art.github.io/kindkirin/trend-diary/ |

- 일기 페이지를 고쳐 달라는 요청을 받으면, 세션에 배정된 브랜치만으로는 웹주소에 반영되지 않는다는 점을
  사용자에게 알리고 `claude/diary-app-p9cjwg`에 반영할지 확인한다.
- 옛 브랜치 이름 `claude/headache-diary-app-p9cjwg`는 2026-11-11에 지금 이름으로 바뀌었다.
- 이 브랜치의 이름을 바꾸거나 삭제하면 Pages 설정을 다시 지정하기 전까지 사이트가 끊긴다.
- 새 페이지는 `<이름>/index.html` 폴더로 추가하면 `https://kindkirin-art.github.io/kindkirin/<이름>/`로 열린다.
- 각 페이지는 파일 하나로 동작하고, 기록은 사용자의 브라우저(localStorage)에만 저장된다.
- 푸시 후 반영까지 1~4분 걸린다.

### 투자일기의 P1 연동

- 2026-12-08에 추세추종 일기에서 투자일기로 이름을 바꿨다. 폴더(`trend-diary/`)와 localStorage 키(`trend-diary-v1`)는
  기존 주소와 기록을 지키려고 그대로 둔다.
- 화면: 모멘텀 포지션(보유/매도 + ver2 목표 비중 글자 표시 `P1_W` 40/30/20/10; 2026-12-09에 비중 슬라이더 `w`를 없앰, 예전 값은 저장만 남음),
  개별 포지션(종목 4칸 + 비중 1~10, `stocks`), 투자 메모(3줄).
  '오늘 규칙대로 했나요?'(`rule`), 포모 강도(`fomo`), 규칙 흔들림 분석은 없앴다. 예전 기록의 `rule`/`fomo`는 지우지 않고
  목록과 CSV에만 보여 준다.
- 모멘텀 포지션 줄은 P1 ver2 자산을 따른다: TQQQ(`tqqq`), 금(`gold`), PDBC(`pdbc`), 이더리움(`eth`, 매도 시 원화 대기).
  TQQQ·PDBC의 대기 문구는 BOXX, 금은 원화 MMF다. BOXX 줄(`boxx`)은 2026-12-12에 없앴고, 예전 기록의 `pos.boxx`는 목록 요약(`NAMES`)과
  CSV의 `BOXX(예전)` 열에만 보여 준다. 각 줄의 매도/재매수 문구는 규칙을 옮긴 고정 문구이고,
  페이지는 시세를 가져오지 않는다. `P1_OUT`은 마지막 매도일(TQQQ 2026-11-02, 이더리움 2026-10-12)이다.
- 2026-12-08 이전 비트코인을 기록한 날에는 `pos.btc`(와 `w.btc`)만 있고 `pos.pdbc`가 없다. 지우지 않고 목록 요약(`NAMES`)과
  CSV의 예전 열에 보여 준다. PDBC 대기 일수는 그 날들을 건너뛰고 센다.
- P1 규칙이 다시 바뀌면 `ASSETS`, `DEFAULT_POS`, `P1_W`, `P1_OUT`, `NAMES`, CSV 열을 함께 고친다.
