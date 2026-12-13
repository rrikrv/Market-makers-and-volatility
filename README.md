# Market makers and volatility: the effect of delta hedging on volatility and liquidity

В baseline-симуляции 120 агентов торгуют акцией через aggregate batch auctioneer. Среди них 40 fundamentalists, 40 momentum traders и 40 option market makers. Маркет-мейкеры выписывают rolling European calls, выставляют bid/ask и держат 0, Black–Scholes Delta или Leland-adjusted Delta акций на каждый опцион. Fundamental value следует Heston dynamics.

## Файлы проекта

Полный отчёт находится в `report/Market_Makers_Volatility_Report.pdf`. Репозиторий: https://github.com/rrikrv/Market-makers-and-volatility. Презентация и материалы для защиты хранятся отдельно и не требуются для запуска модели.

`statement/Statement_of_Contributions.pdf` остаётся незаполненным до внесения фактических contributions и подписей. Код, исходные данные, preregistration и replication-level outputs находятся в `src/`, `tests/`, `data/`, `results/`, `figures/` и `preregistration.json`.

## Дизайн и статистика

Каждый run содержит 1500 шагов. Первые 250 отбрасываются, поэтому все метрики считаются по оставшимся 1250 шагам. На каждую конфигурацию приходится 30 independent replications. Всего выполнено 690 runs: 90 baseline, 300 sensitivity по доле маркет-мейкеров и 300 post-audit runs для пяти inventory spread coefficients.

H1–H3 были зафиксированы в `preregistration.json` с estimator, направлением, H0/H1, test и α = 0.05. Для H1 используется paired t-test после diagnostic, для H2 — Wilcoxon signed-rank, для H3 — Spearman correlation. Primary p-values объединены одной Holm correction. Exact sign test, stratified bootstrap CI и пять spread coefficients добавлены после аудита; исходный файл preregistration сохранён без перезаписи.

Sensitivity использует доли маркет-мейкеров 10%, 20%, 33⅓%, 40% и 50%. Калибровка построена на S&P 500, колонка `GSPC` курсового `stockdata.csv`, период 2007–2016. Поведение агентов, price impact и spread coefficients являются design assumptions. Остаточный дисбаланс заявок поглощает внешний residual counterparty.

## Численные результаты

Для H1 средняя парная разница annualised realised volatility равна 0.015080, или 1.508 percentage points. 95% CI составляет [0.014127, 0.016033], Holm p = 5.20e-24, Cohen's dz = 5.908. Средняя volatility меняется с 22.61% до 24.11%, рост равен 6.67%.

Для H2 медианная парная разница quoted spread равна 13.867 bps при bootstrap 95% CI [13.491, 14.441]. Holm p = 1.86e-09, rank-biserial correlation = 1.0. Все 30 разниц положительны; exact sign test даёт raw p = 1.86e-09.

Spearman ρ для H3 равен 0.9657, stratified-bootstrap 95% CI — [0.9549, 0.9740], Holm p = 4.71e-88. Эффект на volatility увеличивается с 0.353 percentage points при доле 10% до 3.018 percentage points при доле 50%.

При нулевом inventory coefficient средний spread effect равен +0.667 bps, 95% CI [0.630, 0.703], и все 30 пар остаются положительными. В baseline direct inventory channel даёт около 95.2% среднего эффекта. Знак сохраняется при всех пяти проверенных коэффициентах, а величина в основном зависит от inventory-cost assumption.

Quoted spread и Amihud-style illiquidity движутся в разные стороны: spread растёт, Amihud уменьшается из-за gross submitted turnover. Turnover здесь равен сумме абсолютных индивидуальных submitted orders. Bilaterally matched exchange volume в модели отсутствует. Option accounting является flow-only: cash account, expiry settlement и portfolio P&L не рассчитываются, поэтому realised risk reduction и dealer profitability не измеряются.

## Воспроизведение

Нужен Python 3.12. Из корня репозитория выполняются команды:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/run_analysis.py
```

Test suite содержит 12 unit tests. Они проверяют pricing, Greeks, gross turnover, исключение burn-in, quote timing, agent counts и seed reproducibility. Отдельный test сравнивает exact spread decomposition с фактическим quoted spread.

`results/baseline_replications.csv` содержит 90 записей, `sensitivity_replications.csv` — 300, `spread_robustness_replications.csv` — ещё 300. Основные тесты находятся в `results/statistical_tests.json`, пять sensitivity effects — в `sensitivity_effects.csv`, разложение spread — в `spread_robustness_effects.csv`. Число runs и seeds записаны в `run_manifest.json`, а журнал расчёта сохранён в `run_log.txt`.

## Перед сдачей

Имена участников и URL репозитория уже указаны в PDF-отчёте. Statement заполняется фактическими индивидуальными contributions, согласованными с commit history, и подписывается всеми участниками. Необходимо открыть instructor access к репозиторию и указать его URL в statement. Дату preregistration следует сверить с first-commit history.

При загрузке в classroom один участник указывает фамилии всей команды в комментарии. Презентация сдаётся отдельно, если требуется преподавателем.

## Источники

Модель использует Lecture 7 для Greeks и Delta hedging, Lecture 8 для Heston, Lecture 10 для Leland, а также Homework 4 и Seminar 9. В отчёте обсуждаются 12 scientific sources с DOI, JSTOR и SSRN identifiers.

