import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
app = FastAPI(title='Time Series Forecasting Model')
app.mount('/static', StaticFiles(directory=BASE / 'static'), name='static')

def page(name):
    return FileResponse(BASE / 'templates' / f'{name}.html', media_type='text/html')

@app.get('/')
def root(): return page('index')

@app.get('/preprcess', include_in_schema=False)
@app.get('/preprocess')
def preprocess(): return page('preprocess')

@app.get('/nondl')
def nondl(): return page('nondl')

@app.get('/dl')
def dl(): return page('dl')

@app.get('/analysis')
def analysis(): return page('analysis')

@app.get('/demo')
def demo(): return page('demo')


@app.get('/demo/submission.csv')
def download_submission():
    path = BASE / 'nondl' / 'submission.csv'
    if not path.is_file():
        raise HTTPException(status_code=404, detail='Submission CSV is unavailable')
    return FileResponse(path, media_type='text/csv', filename='submission.csv')


@app.get('/api/config')
def config():
    space_url = os.environ.get('HF_SPACE_URL', '')
    return {'hf_url': os.environ.get('HF_URL') or space_url, 'hf_space_url': space_url}

@app.get('/api/audit')
def audit():
    p = BASE / 'data' / 'audit.json'
    if not p.is_file():
        raise HTTPException(status_code=404, detail='Run audit_data.py first')
    return json.loads(p.read_text(encoding='utf-8'))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
