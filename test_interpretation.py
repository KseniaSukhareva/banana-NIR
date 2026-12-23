import unittest
from io import BytesIO
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from main import app

class TestInterpretation(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        d=pd.read_csv(BytesIO(self.c.get('/api/demo').content))
        d['series']=np.repeat(['A','B','C'],16)
        d['date']=np.tile(np.repeat(['01.12','07.12'],8),3)
        d['position']=np.tile(['start','end'],24)
        d['signal_units']='ABSORBANCE'
        self.data=d.to_csv(index=False).encode()
    def post(self,path,params={},extra={}):
        return self.c.post(path,data=params,files={'file':('a.csv',self.data),**extra})
    def test_interpretation(self):
        r=self.post('/api/analyze',{'kind':'absorbance'})
        self.assertEqual(r.status_code,200,r.text[:500])
        d=r.json()['interpretation']
        self.assertEqual(len(d['series']),3)
        self.assertEqual(len(d['temporal']),6)
        self.assertEqual(len(d['positional']),3)
        self.assertEqual(len(d['groups']),48)
        self.assertTrue(d['findings'])
    def test_export_all(self):
        r=self.post('/api/export')
        self.assertEqual(r.status_code,200)
        d=pd.read_csv(BytesIO(r.content))
        self.assertEqual(len(d),96)
        self.assertEqual(set(d.signal_type),{'original','processed'})
    def test_external_compare(self):
        f={'reference':('ref.csv',self.data)}
        p={'kind':'absorbance','refkind':'absorbance','confirm':'true'}
        r=self.post('/api/compare',p,f)
        self.assertEqual(r.status_code,200,r.text[:500])
        self.assertEqual(len(r.json()['results']),48)
        self.assertEqual(self.post('/api/compare',{**p,'confirm':'false'},f).status_code,422)
        self.assertEqual(self.post('/api/compare',{**p,'refkind':'raw'},f).status_code,422)
        d=pd.read_csv(BytesIO(self.data))
        for w in [c for c in d.columns if c.isdigit()]:d.rename(columns={w:str(int(w)-700)},inplace=True)
        self.assertEqual(self.post('/api/compare',p,{'reference':('ref.csv',d.to_csv(index=False).encode())}).status_code,422)
    def test_signal_guess(self):
        self.assertEqual(self.post('/api/inspect').json()['signal_kind'],'absorbance')
