1. pwd
2. cd to wherever you have it installed to the 
3. cd berka_model
4. python3 -m venv venv
5. source venv/bin/activate
6. pip install pandas numpy scikit-learn joblib quantile-forest openpyxl streamlit
7. python prepare_data.py --data-dir ~/Downloads/BerkaBankDataset --trans ~/trans.csv
8. python balance_model.py train --data model_df_py.csv
9. python balance_model.py template > inputs.json
10. python balance_model.py predict --json inputs.json
11. python -m streamlit run berka_app.py

