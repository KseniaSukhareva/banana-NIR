import unittest
from fastapi.testclient import TestClient
from main import app
from io import BytesIO
import pandas as pd
import numpy as np
class TestApp(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        self.demo=self.c.get('/api/demo').content
    def upload(self,path,data=None,extra=None):
        files={'file':('demo.csv',self.demo,'text/csv')}
        if extra: files.update(extra)
        return self.c.post(path,files=files,data=data or {})
    def test_ui_and_health(self):
        self.assertIn('Banana NIR', self.c.get('/').text)
        self.assertEqual(self.c.get('/health').json()['status'],'ok')
        self.assertEqual(self.c.get('/static/app.js').status_code,200)
    def test_inspect(self):
        r=self.upload('/api/inspect'); self.assertEqual(r.status_code,200,r.text); self.assertEqual(r.json()['samples'],48)
    def test_all_preprocessings(self):
        for method in ['raw','SNV','MSC','SG','D1','D2','SNV+D1']:
            r=self.upload('/api/analyze',{'method':method}); self.assertEqual(r.status_code,200,r.text); self.assertEqual(len(r.json()['pca']['scores']),48)
    def test_regression_and_prediction(self):
        r=self.upload('/api/train',{'target':'synthetic_brix','group':'fruit_id','algorithm':'PLS','confirm':'true'}, {'prediction':('new.csv',self.demo,'text/csv')})
        self.assertEqual(r.status_code,200,r.text); b=r.json()
        self.assertEqual(b['groups'],24); self.assertEqual(b['folds'],5)
        self.assertEqual(len(b['predictions']),48); self.assertTrue(np.isfinite(b['metrics']['RMSE']))
    def test_classification(self):
        r=self.upload('/api/train',{'target':'synthetic_stage','group':'fruit_id','algorithm':'SVM','task':'classification'})
        self.assertEqual(r.status_code,200,r.text); self.assertEqual(len(r.json()['confusion']),4)
    def test_reference_benchmarks(self):
        r=self.c.get('/api/reference')
        self.assertEqual(r.status_code,200)
        d=r.json()
        self.assertEqual(d['Spect']['train']+d['Spect']['test'],22695)
        self.assertEqual(d['ds_34']['train']+d['ds_34']['test'],26885)
        self.assertEqual(d['Mesa']['samples'],516)
        self.assertEqual(d['Mesa']['groups'],264)
        self.assertEqual(len(d['cereals']['files']),19)
        self.assertEqual(sum(sum(row) for row in d['Spect']['confusion']),6809)
    def test_bad_range(self):
        self.assertEqual(self.upload('/api/analyze',{'lo':900}).status_code,422)
    def test_missing_group(self):
        self.assertEqual(self.upload('/api/train',{'target':'synthetic_brix','group':'missing'}).status_code,422)
    def test_vertical_xlsx(self):
        f=BytesIO(); pd.DataFrame({'nm':np.arange(1100,2201,6),'banana1':np.arange(184)/1000,'banana2':np.arange(184)/900}).to_excel(f,index=False)
        r=self.c.post('/api/analyze',files={'file':('vertical.xlsx',f.getvalue())},data={'method':'SNV'})
        self.assertEqual(r.status_code,200,r.text); self.assertEqual(r.json()['count'],2)
    def test_incompatible_prediction(self):
        frame=pd.read_csv(BytesIO(self.demo)); frame=frame.drop(columns=['1100','1106'])
        r=self.upload('/api/train',{'target':'synthetic_brix','group':'fruit_id','confirm':'true'},{'prediction':('short.csv',frame.to_csv(index=False).encode())})
        self.assertEqual(r.status_code,422)
if __name__=='__main__': unittest.main()
