# 저장소 안내

## P1 포트폴리오 (현재 기준: ver1)

사용자가 운용 중인 P1은 ver1(비트코인 20%)이다. 2026-12-03에 ver2(비트코인 대신 PDBC)로 바꿨다가
2026-12-04에 ver1으로 되돌렸다. 기준 문서는 claude.ai 아티팩트 "P1 모멘텀"
(https://claude.ai/artifact/CrmQKjHtPYW3uYPWetCCiV)이고, "P1 모멘텀 ver2"
(https://claude.ai/artifact/9GSxPrAjeDQfTtvKtRC3PV)는 비교용 대안으로만 남아 있다.

| 자산 | 비중 | 규칙 | 매도 시 |
|---|---|---|---|
| TQQQ 스위칭 | 40% | 일봉 종가 vs 200일선, 1% 밴드. 위 3일 연속 매수, 아래 2일 연속 매도. 익절 시 SCHD로 | SGOV |
| 금 (KRX 금현물) | 30% | 기본은 보유. 선택: 원화 금 월봉 12개월선 5% 밴드, 2개월 확인 | - |
| 비트코인 (업비트 BTC/KRW) | 20% | 09:00 KST 일봉 종가 vs 30일선, 2% 밴드. 대안: 120일선 1% 밴드 | 원화 현금 |
| SGOV | 10% | 보유 | - |

- 매년 마지막 미국 거래일에 40 / 30 / 20 / 10으로 리밸런싱한다.
- 사용자가 다시 바꾸자고 하기 전에는 PDBC를 P1 자산으로 다루지 않는다. 단, 2026-12-08 사용자 요청으로 투자일기의
  모멘텀 포지션은 비트코인 대신 PDBC(ver2 규칙)를 기록한다.
- 백테스트 코드는 `claude/backtest` 브랜치의 `portfolio/`에 있다. 그 안의 `FINAL_RULES.md`가 ver1 규칙의
  텍스트 정본이고(맨 아래에 ver2 PDBC 규칙을 참고로 남김), ver2 근거는 같은 폴더 `README.md`의 PDBC 절들이다.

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
- 화면: 모멘텀 포지션(보유/매도 + ver2 목표 비중 글자 표시 `P1_W`; 2026-12-09에 비중 슬라이더 `w`를 없앰, 예전 값은 저장만 남음), 개별 포지션(종목 4칸 + 비중 1~10, `stocks`), 투자 메모(3줄).
  '오늘 규칙대로 했나요?'(`rule`), 포모 강도(`fomo`), 규칙 흔들림 분석은 없앴다. 예전 기록의 `rule`/`fomo`는 지우지 않고
  목록과 CSV에만 보여 준다.
- 모멘텀 포지션 줄 순서(2026-12-09): TQQQ(`tqqq`), 금(`gold`, 설명은 기본 보유 문구), PDBC(`pdbc`, P1 ver2의 월말 DBC
  수정종가 10개월선 5%), 이더리움(`eth`, ver2의 업비트 일봉 20일선 2%, 매도 시 원화 대기), BOXX(`boxx`, 보유).
  TQQQ·금·PDBC의 대기 문구는 BOXX다.
  2026-12-08 사용자 요청으로 비트코인(`btc`)을 PDBC로 바꿨다. 매도/재매수 문구는 규칙을 옮긴 고정 문구이고, 페이지는 시세를 가져오지 않는다.
- 비트코인을 기록한 날에는 `pos.btc`(와 `w.btc`)만 있고 `pos.pdbc`가 없다. 지우지 않고 목록 요약(`NAMES`)과 CSV의 예전 열에 보여 준다.
  PDBC 대기 일수는 그 날들을 건너뛰고 센다.
- P1 규칙이 다시 바뀌면 `ASSETS`, `DEFAULT_POS`, `P1_W`, `P1_OUT`, `NAMES`, CSV 열을 함께 고친다.
