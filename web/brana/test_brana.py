"""python -m unittest (bez sítě a bez skutečného PC)"""
import asyncio
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import brana
from brana import PRAHA, Brana, aplikace

VOLNO = {'gpu': 0, 'hra': False, 'prace': False, 'clovek': False, 'zatez': 0.1, 'model': 'active'}


class FakePC:
    URL = ''

    def __init__(self):
        self.s, self.akce = None, []

    async def sonda(self):
        return self.s

    async def probud(self):
        await asyncio.sleep(0.01)
        self.akce.append('wol')
        return True

    async def zapni_model(self):
        self.akce.append('start')

    async def vypni_model(self):
        self.akce.append('stop')

    async def vypni_pc(self):
        self.akce.append('off')


class Testy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.cas = datetime(2026, 12, 15, 12, 0, tzinfo=PRAHA).timestamp()
        p = mock.patch.object(brana, 'ted', lambda: self.cas)
        p.start()
        self.addCleanup(p.stop)
        self.pc = FakePC()
        self.b = self.nova()

    def nova(self):
        b = Brana(self.pc, Path(self.d.name) / 's.json', Path(self.d.name) / 'pauza')

        async def info():
            b.info = {'device': 'test'}
            return True
        b.nacti_info = info
        return b

    def v(self, h, m=0):
        self.cas = datetime(2026, 12, 15, h, m, tzinfo=PRAHA).timestamp()

    async def nabehni(self):
        await self.b.krok()
        self.assertIsNone(await self.b.probud())
        self.pc.s = dict(VOLNO)
        await self.b.krok()
        self.assertEqual(self.b.stav, 'pripraveno')

    async def vypni(self):
        self.pc.s = None
        await self.b.krok()
        await self.b.krok()
        self.assertEqual(self.b.stav, 'vypnuto')

    async def test_sto_kliknuti_jeden_paket(self):
        await self.b.krok()
        r = await asyncio.gather(*[self.b.probud() for _ in range(100)])
        self.assertEqual((self.pc.akce, r.count(None)), (['wol'], 1))

    async def test_hodiny(self):
        for h, m, jde in ((7, 59, False), (8, 0, True), (21, 59, True), (22, 0, False), (3, 0, False)):
            self.v(h, m)
            b = self.b
            b.stav = 'vypnuto'
            self.assertEqual(b.proc_nebudit() is None, jde, (h, m))

    async def test_denni_limit_prezije_restart(self):
        for h in (9, 11, 13, 15):
            self.v(h)
            self.b.stav = 'vypnuto'
            self.assertIsNone(await self.b.probud())
        self.v(18)
        self.b = self.nova()
        await self.b.krok()
        self.assertIn('zítra', self.b.proc_nebudit())

    async def test_rozestup(self):
        await self.b.krok()
        await self.b.probud()
        self.cas += brana.START_LIMIT + 1
        await self.b.krok()
        self.assertEqual(self.b.stav, 'vypnuto')
        self.assertIn('12:3', self.b.proc_nebudit())

    async def test_nebudi_kdyz_karel_prave_vypnul(self):
        self.pc.s = {**VOLNO, 'clovek': True}
        await self.b.krok()
        await self.vypni()
        self.cas += 59 * 60
        self.assertIsNotNone(self.b.proc_nebudit())
        self.cas += 2 * 60
        self.assertIsNone(self.b.proc_nebudit())

    async def test_rucni_vypnuti_probuzeneho_pc(self):
        await self.nabehni()
        self.cas += 40 * 60
        self.b.naposledy_dotaz = self.cas
        await self.vypni()
        self.assertIsNotNone(self.b.proc_nebudit())

    async def test_jeden_vypadek_neni_vypnuti(self):
        self.pc.s = dict(VOLNO)
        await self.b.krok()
        self.pc.s = None
        await self.b.krok()
        self.assertEqual(self.b.stav, 'pripraveno')

    async def test_hra_vypne_model_a_pak_se_vrati(self):
        await self.nabehni()
        self.pc.s = {**VOLNO, 'hra': True, 'clovek': True}
        await self.b.krok()
        self.assertEqual((self.b.stav, self.pc.akce[-1]), ('zaneprazdnen', 'stop'))
        self.pc.s = {**VOLNO, 'model': 'inactive', 'clovek': True}
        await self.b.krok()
        self.assertEqual(self.b.stav, 'zaneprazdnen')
        self.cas += brana.KLID + 1
        await self.b.krok()
        self.assertEqual((self.b.stav, self.pc.akce[-1]), ('nacita', 'start'))

    async def test_gpu_vytizeni_nasim_dotazem_nevadi(self):
        await self.nabehni()
        self.pc.s = {**VOLNO, 'gpu': 99}
        self.b.naposledy_dotaz = self.cas
        for _ in range(3):
            await self.b.krok()
        self.assertEqual(self.b.stav, 'pripraveno')
        self.cas += 60
        await self.b.krok()
        await self.b.krok()
        self.assertEqual(self.b.stav, 'zaneprazdnen')

    async def test_automaticke_vypnuti(self):
        await self.nabehni()
        self.cas += brana.NECINNOST + 1
        await self.b.krok()
        self.assertEqual(self.pc.akce[-1], 'off')
        await self.b.krok()
        self.assertEqual(self.pc.akce.count('off'), 1)
        await self.vypni()
        self.assertEqual(self.b.trvale['vypnuto'], 0)

    async def test_nevypne_kdyz_se_nekdo_prihlasil_nebo_trenuje(self):
        for co in ('clovek', 'prace'):
            self.setUp()
            await self.nabehni()
            self.pc.s = {**VOLNO, co: True}
            await self.b.krok()
            self.pc.s = dict(VOLNO)
            self.cas += 5 * 3600
            await self.b.krok()
            self.v(23)
            await self.b.krok()
            self.assertNotIn('off', self.pc.akce)

    async def test_nevypne_pc_ktere_zapnul_karel(self):
        self.pc.s = dict(VOLNO)
        await self.b.krok()
        self.cas += 5 * 3600
        await self.b.krok()
        self.assertNotIn('off', self.pc.akce)

    async def test_restart_brany_zachova_kdo_budil(self):
        await self.nabehni()
        self.b = self.nova()
        await self.b.krok()
        self.assertNotIn('off', self.pc.akce)
        self.cas += brana.NECINNOST + 1
        await self.b.krok()
        self.assertEqual(self.pc.akce[-1], 'off')

    async def test_po_22_vypne_probuzene(self):
        self.v(21, 50)
        await self.nabehni()
        self.v(22, 0)
        await self.b.krok()
        self.assertEqual(self.pc.akce[-1], 'off')

    async def test_pauza(self):
        await self.b.krok()
        self.b.pauza_soubor.touch()
        self.assertIsNotNone(await self.b.probud())
        self.assertEqual(self.pc.akce, [])

    async def test_fronta_http(self):
        soubezne = [0, 0]

        async def gen(req):
            soubezne[0] += 1
            soubezne[1] = max(soubezne)
            await asyncio.sleep(0.05)
            soubezne[0] -= 1
            return web.Response(text='data: {"token": "ahoj"}\n\ndata: {"done": true}\n\n')
        app = web.Application()
        app.router.add_post('/api/generate', gen)
        model = TestServer(app)
        await model.start_server()
        self.pc.URL = str(model.make_url('')).rstrip('/')
        self.pc.s = dict(VOLNO)
        async with TestClient(TestServer(aplikace(self.b))) as c:
            await asyncio.sleep(0.05)

            async def dotaz(ip, **h):
                r = await c.post('/api/generate', data=json.dumps({'prompt': 'x'}), headers={'CF-Connecting-IP': ip, **h})
                return r.status, await r.text()
            r = await asyncio.gather(*[dotaz(f'10.0.0.{i}') for i in range(12)])
            self.assertEqual([s for s, _ in r].count(200), brana.MAX_FRONTA + 1)
            self.assertEqual([s for s, _ in r].count(429), 11 - brana.MAX_FRONTA)
            self.assertTrue(all('ahoj' in t for s, t in r if s == 200))
            self.assertTrue(any('"fronta"' in t for _, t in r))
            self.assertEqual(soubezne[1], 1)
            self.assertEqual(len(self.b.fronta), 0)
            r = await asyncio.gather(dotaz('10.1.0.1'), dotaz('10.1.0.1'))
            self.assertEqual(sorted(s for s, _ in r), [200, 429])
            self.assertEqual((await dotaz('10.3.0.1', Origin='https://zly.example'))[0], 403)
            self.b.stav = 'zaneprazdnen'
            self.assertEqual((await dotaz('10.4.0.1'))[0], 503)
        await model.close()

    async def test_hodinovy_limit(self):
        self.assertEqual(sum(self.b.dotaz_povolen('a') for _ in range(100)), brana.DOTAZU_HODINA)
        self.assertTrue(self.b.dotaz_povolen('b'))
        self.cas += 3601
        self.assertTrue(self.b.dotaz_povolen('a'))

    async def test_info_stranka(self):
        async with TestClient(TestServer(aplikace(self.b))) as c:
            r = await c.get('/info')
            self.assertEqual(r.status, 200)
            body = await r.text()
            self.assertIn('MiniGPT-CZ', body)
            self.assertIn('Technický přehled', body)


if __name__ == '__main__':
    unittest.main()
