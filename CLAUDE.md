# 저장소 안내

## P1 포트폴리오 (현재 기준: ver2, 2026-12-03)

사용자가 운용 중인 P1은 ver2다. 비중과 규칙의 기준 문서는 claude.ai 아티팩트 "P1 모멘텀 ver2"
(https://claude.ai/artifact/9GSxPrAjeDQfTtvKtRC3PV)이고, ver1 문서 "P1 모멘텀"
(https://claude.ai/artifact/CrmQKjHtPYW3uYPWetCCiV)은 비교용으로만 남아 있다.

| 자산 | 비중 | 규칙 | 매도 시 |
|---|---|---|---|
| TQQQ 스위칭 | 40% | 일봉 종가 vs 200일선, 1% 밴드. 위 3일 연속 매수, 아래 2일 연속 매도. 익절 시 SCHD로 | SGOV |
| 금 (KRX 금현물) | 30% | 기본은 보유. 선택: 원화 금 월봉 12개월선 5% 밴드, 2개월 확인 | - |
| PDBC 원자재 | 20% | 월말 DBC 수정종가 vs 10개월선, 5% 밴드. 다음 거래일에 매매 | SGOV |
| SGOV | 10% | 보유 | - |

- 매년 마지막 미국 거래일에 40 / 30 / 20 / 10으로 리밸런싱한다.
- ver1에서 비트코인(업비트, 30일선 2% 밴드)이던 20%를 ver2에서 PDBC로 바꿨다. 새 작업에서
  비트코인을 P1 자산으로 다루지 않는다.
- PDBC 신호는 PDBC 시세가 아니라 DBC 수정종가(또는 배당 수정 PDBC)로 본다. PDBC는 12월에 큰
  분배금을 줘서 분배락 날 시세가 떨어지는데, 이를 매도 신호로 해석하면 안 된다.
- 백테스트 코드는 `claude/backtest` 브랜치의 `portfolio/`에 있다. 그 안의 `FINAL_RULES.md`가 ver2 규칙의
  텍스트 정본이고(맨 아래에 ver1 비트코인 규칙을 참고로 남김), 근거는 같은 폴더 `README.md`의 PDBC 절들이다.

## 일기 웹페이지 (GitHub Pages)

GitHub Pages는 `claude/diary-app-p9cjwg` 브랜치의 루트(`/`)를 서비스한다.
일기 웹페이지의 변경은 이 브랜치에 들어가야 웹주소에 반영된다.

| 페이지 | 파일 | 주소 |
|---|---|---|
| 두통일기 | `headache-diary/index.html` | https://kindkirin-art.github.io/kindkirin/headache-diary/ |
| 추세추종 일기 | `trend-diary/index.html` | https://kindkirin-art.github.io/kindkirin/trend-diary/ |

- 일기 페이지를 고쳐 달라는 요청을 받으면, 세션에 배정된 브랜치만으로는 웹주소에 반영되지 않는다는 점을
  사용자에게 알리고 `claude/diary-app-p9cjwg`에 반영할지 확인한다.
- 옛 브랜치 이름 `claude/headache-diary-app-p9cjwg`는 2026-11-11에 지금 이름으로 바뀌었다.
- 이 브랜치의 이름을 바꾸거나 삭제하면 Pages 설정을 다시 지정하기 전까지 사이트가 끊긴다.
- 새 페이지는 `<이름>/index.html` 폴더로 추가하면 `https://kindkirin-art.github.io/kindkirin/<이름>/`로 열린다.
- 각 페이지는 파일 하나로 동작하고, 기록은 사용자의 브라우저(localStorage)에만 저장된다.
- 푸시 후 반영까지 1~4분 걸린다.

### 추세추종 일기의 P1 연동

- 포지션 줄은 P1 ver2 자산을 따른다: TQQQ(`tqqq`), PDBC(`pdbc`), 금(`gold`). 각 줄의 매도/재매수 문구는
  ver2 규칙을 옮긴 고정 문구이고, 페이지는 시세를 가져오지 않는다.
- 2026-12-03까지의 기록에는 `pos.btc`(ver1 비트코인)가 남아 있다. 지우지 않고, 분석의 대기 일수 계산에만 쓴다.
- P1 규칙이 다시 바뀌면 `ASSETS`, `DEFAULT_POS`, `P1_OUT`, CSV 열, 분석의 자산 신호를 함께 고친다.
