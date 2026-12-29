# Portfolio examples in 3.0.0

[Notebook 20](../20-portfolio_decision_report.ipynb) runs offline. Start with [portfolio.json](../examples/portfolio.json), which defines a fictional portfolio of eleven funds. The tickers identify instruments for the live examples. Prices, capitalisations, equity fractions and weights are illustrative. The valuation date labels the scenario and does not trigger a historical data download.

## Change the example privately

Keep the public notebooks on their default configuration. Copy the JSON and notebook into the ignored Personal-Portfolio folder. Launch Jupyter from the repository root with the root on the Python path, for example with Start-RiskOptimaNotebooks.ps1. In the private notebook use the following call from the directory containing your JSON.

```python
from examples.portfolio_decision import load_portfolio, decision_report

settings, funds = load_portfolio("my-portfolio.json")
exposure, correlations, decision = decision_report(settings, funds)
print(decision.summary)
if decision.selected_plan is not None:
    print(decision.selected_plan.orders)
```

Keep the eleven fund identifiers and their ticker mapping. Fill in each weight_pct and target_pct as a percentage, with each column totalling 100. Use 12 for 12%. For equity_fraction, use 0.4 for 40%. All amounts are GBP. Use closing prices in pounds per unit, converting pence to pounds first. The examples infer opening units from invested value, weights and prices. A rounded weight can imply a fractional opening position. Orders change positions in whole units.

| Input | Interpretation |
| --- | --- |
| invested | Value of positions before the cash contribution |
| contribution | Available cash before trading |
| reserve | Minimum cash to keep after costs |
| tolerance_pct | Allowed absolute deviation from each target in percentage points |
| fee_bps | Proportional cost on both purchases and sales in basis points |
| price | Assumed execution price per unit |
| equity_fraction | Model equity allocation within a fund. The balance represents bonds. |

The shared studies use the opening allocation and simulated returns. Notebook 20 alone applies the full trading policy. The short drift illustrations in 15 to 17 use a separate 10 bp example with fractional orders and a separate fee reserve. Their underlying tutorials use independent worked inputs. Notebook 09 uses a longer simulated path for its own method comparison. Live examples depend on vendor data.

The planner compares hold, cash-only and minimum-cost policies under the same inputs. The lowest-cost eligible choice may still carry more risk. If no plan meets the constraints, review the reported reasons before making any change. The stress is hypothetical. Correlation does not measure underlying securities overlap. This is an educational model with immediate settlement and no tax calculation.

Personal files and generated outputs can contain identifying information. Never commit them. Public examples never look for an account file. The older CSV interface remains available for explicitly selected local scenarios.
