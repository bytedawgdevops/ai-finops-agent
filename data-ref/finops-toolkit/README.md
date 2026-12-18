# Microsoft FinOps toolkit open data

`Services.csv` comes from the Microsoft FinOps toolkit open data
(<https://microsoft.github.io/finops-toolkit/open-data>), MIT licence, downloaded 18 Dec 2026
(toolkit v15 era). SHA-256: `80235d624655498839e181e17dc939390dbc2265daac1c5529cfbc1fa9fe3ad5`.

`finops/pipeline.py` uses it to map each charge's `x_ResourceType` to a FOCUS `ServiceCategory`
when a row doesn't carry one, so AI spend ("AI and Machine Learning") can be separated from the rest
of the Azure bill. Refresh with `scripts/update-open-data.sh` and review the diff in a pull request.
