@echo off
echo Installing required packages...
python -m pip install -r requirements.txt

echo Starting the Streamlit dashboard...
python -m streamlit run app_with_ai.py

pause