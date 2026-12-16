"""Brána pro gpt.kacapek.dev: běží pořád na think-serveru, model běží na cachyPC.

- servíruje stránku a říká, v jakém stavu je počítač,
- na žádost ho probudí (Wake-on-LAN), ale jen v mezích pravidel níž,
- dotazy řadí do jedné fronty a posílá je modelu,
- když Karel hraje nebo se trénuje, model na PC vypne,
- PC probuzené z webu zase vypne, když ho nikdo nepoužívá.

Vypnutí buzení i modelu: touch web/brana/pauza   (zpátky: rm)
"""

import asyncio
import collections
import ipaddress
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from aiohttp import ClientError, ClientSession, ClientTimeout, web

ZDE = Path(__file__).resolve().parent
PRAHA = ZoneInfo('Europe/Prague')
LOG = logging.getLogger('brana')

OD, DO = 8, 22                  # kdy jde budit (hodiny, pražský čas)
MAX_BUZENI_DEN = 4              # dohromady pro všechny
ROZESTUP = 30 * 60              # nejmíň mezi dvěma buzeními
PO_VYPNUTI = 60 * 60            # po vypnutí Karlem nebudit
START_LIMIT = 4 * 60            # za jak dlouho musí PC naběhnout
NECINNOST = 20 * 60             # pak se PC probuzené z webu vypne
KLID = 5 * 60                   # jak dlouho musí být PC volné, než se model vrátí
MAX_FRONTA = 8                  # čekající dotazy
DOTAZU_HODINA = 40              # na jednu adresu
GPU_PRAH = 40                   # % vytížení cizí prací


def ted():
    return time.time()


class Pocitac:
    """Vše, co sahá na cachyPC. Příkazy jsou pevné, z webu do nich nejde nic."""
    HOST = '100.111.86.83'
    URL = f'http://{HOST}:8088'
    SSH = ['ssh', '-i', '/home/server/.ssh/id_ed25519', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4',
           '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2', '-o', 'ControlMaster=auto',
           '-o', 'ControlPath=/run/user/%i/brana-%C', '-o', 'ControlPersist=60', f'karel@{HOST}', 'bash -s']
    SONDA = r'''
echo "gpu=$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | sort -n | tail -1)"
hra=0
pgrep -f 'SteamLaunch AppId|steamapps/common/|wineserver|gamescope|net\.minecraft|lutris-wrapper|\.exe( |$)' >/dev/null && hra=1
gamemoded -s 2>/dev/null | grep -q 'is active' && hra=1
echo "hra=$hra"
prace=0
pgrep -f 'src/(sft|dpo|train[a-z_]*|trenuj[a-z_]*)\.py|llama-server|ollama runner' >/dev/null && prace=1
echo "prace=$prace"
clovek=0
for s in $(loginctl list-sessions --no-legend | awk '{print $1}'); do
  # grafické nebo místní přihlášení; SSH bez terminálu (třeba tahle sonda) se nepočítá
  p=$(loginctl show-session "$s" -p Class -p Type | tr '\n' ' ')
  case "$p" in *Class=greeter*) ;; *Type=x11*|*Type=wayland*|*Type=mir*) clovek=1;; esac
done
[ -n "$(who)" ] && clovek=1
pgrep -x 'tmux: server|claude' >/dev/null && clovek=1
echo "clovek=$clovek"
echo "zatez=$(cut -d' ' -f1 /proc/loadavg)"
echo "model=$(systemctl --user is-active minigpt-web.service)"
'''

    async def _ssh(self, skript, limit=12):
        p = await asyncio.create_subprocess_exec(*self.SSH, stdin=asyncio.subprocess.PIPE,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            out, _ = await asyncio.wait_for(p.communicate(skript.encode()), limit)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()
            return None
        return out.decode(errors='replace') if p.returncode == 0 else None

    async def sonda(self):
        out = await self._ssh(self.SONDA)
        if out is None:
            return None
        d = dict(r.split('=', 1) for r in out.splitlines() if '=' in r)
        if 'model' not in d:
            return None
        return {'gpu': int(d.get('gpu') or 0), 'hra': d.get('hra') == '1', 'prace': d.get('prace') == '1',
                'clovek': d.get('clovek') == '1', 'zatez': float(d.get('zatez') or 0), 'model': d['model']}

    async def probud(self):
        p = await asyncio.create_subprocess_exec('/home/server/bin/cachypc', 'wake', '--no-wait',
                                                 stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        return await asyncio.wait_for(p.wait(), 30) == 0

    async def zapni_model(self):
        await self._ssh('systemctl --user start --no-block minigpt-web.service')

    async def vypni_model(self):
        await self._ssh('systemctl --user stop minigpt-web.service', 25)

    async def vypni_pc(self):
        await self._ssh('sudo -n /usr/bin/systemctl poweroff')


class Brana:
    def __init__(self, pc, stav_soubor=ZDE / 'stav.json', pauza_soubor=ZDE / 'pauza'):
        self.pc, self.stav_soubor, self.pauza_soubor = pc, Path(stav_soubor), Path(pauza_soubor)
        self.stav = 'zjistuju'
        self.info = None
        self.sit = None                     # ClientSession
        self.gpu_vysoko = 0
        self.naposledy_obsazeno = 0.0
        self.naposledy_dotaz = 0.0
        self.online_od = 0.0
        self.vypadky = 0
        self.zadano_vypnuti = False
        self.fronta = collections.deque()   # čekající i právě běžící (první)
        self.posun = asyncio.Condition()
        self.dotazy = collections.defaultdict(collections.deque)
        self.zamek_buzeni = asyncio.Lock()
        self.trvale = {'buzeni': [], 'probuzeno_webem': False, 'vypnuto': 0.0, 'bylo_online': False}
        try:
            self.trvale.update(json.loads(self.stav_soubor.read_text()))
        except (OSError, ValueError):
            pass

    def uloz(self):
        tmp = self.stav_soubor.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.trvale))
        tmp.replace(self.stav_soubor)

    # ---- pravidla buzení ----

    @staticmethod
    def v_hodinach():
        return OD <= datetime.fromtimestamp(ted(), PRAHA).hour < DO

    def proc_nebudit(self):
        """Důvod, proč teď nejde budit, nebo None."""
        if self.stav != 'vypnuto':
            return 'Počítač teď budit nejde.'
        if self.pauza_soubor.exists():
            return 'Buzení je teď vypnuté.'
        if not self.v_hodinach():
            return f'Budit jde jen od {OD} do {DO} hodin.'
        dnes = datetime.fromtimestamp(ted(), PRAHA).date()
        b = self.trvale['buzeni']
        if sum(datetime.fromtimestamp(t, PRAHA).date() == dnes for t in b) >= MAX_BUZENI_DEN:
            return 'Dnes už se počítač budil dost. Zkus to zítra.'
        volno = max((b[-1] + ROZESTUP) if b else 0, self.trvale['vypnuto'] + PO_VYPNUTI)
        if volno > ted():
            return f'Znovu půjde probudit v {datetime.fromtimestamp(volno + 59, PRAHA):%H:%M}.'
        return None

    async def probud(self):
        async with self.zamek_buzeni:       # sto kliknutí naráz = jeden paket
            duvod = self.proc_nebudit()
            if duvod:
                return duvod
            # zapsat předem: i nepovedený pokus se počítá do limitu
            self.trvale['buzeni'] = [t for t in self.trvale['buzeni'] if t > ted() - 2 * 86400] + [ted()]
            self.trvale['probuzeno_webem'] = True
            self.uloz()
            self.stav = 'startuje'
            LOG.info('budím PC')
            try:
                ok = await self.pc.probud()
            except (OSError, asyncio.TimeoutError):
                ok = False
            if not ok:
                LOG.error('buzení selhalo')
                self.stav = 'vypnuto'
                self.trvale['probuzeno_webem'] = False
                self.uloz()
                return 'Buzení se nepovedlo.'
            return None

    # ---- sledování PC ----

    async def krok(self):
        s = await self.pc.sonda()
        if s is None:
            return self.krok_offline()
        self.vypadky = 0
        if not self.trvale['bylo_online']:
            self.online_od = ted()
            self.trvale['bylo_online'] = True
            self.uloz()
            LOG.info('PC je online (probuzené webem: %s)', self.trvale['probuzeno_webem'])
        if self.zadano_vypnuti:
            return
        self.online_od = self.online_od or ted()

        # vytížení GPU počítám jako cizí práci, jen když zrovna negeneruje náš model
        nase = bool(self.fronta) or ted() - self.naposledy_dotaz < 30 or s['model'] == 'activating'
        self.gpu_vysoko = self.gpu_vysoko + 1 if s['gpu'] >= GPU_PRAH and not nase else 0
        obsazeno = s['hra'] or s['prace'] or self.gpu_vysoko >= 2
        if (s['clovek'] or obsazeno) and self.trvale['probuzeno_webem']:
            LOG.info('PC si někdo převzal, samo se už nevypne')
            self.trvale['probuzeno_webem'] = False
            self.uloz()
        if obsazeno or self.pauza_soubor.exists():
            if obsazeno:
                self.naposledy_obsazeno = ted()
            self.stav = 'zaneprazdnen'
            if s['model'] in ('active', 'activating'):
                LOG.info('uvolňuju GPU')
                await self.pc.vypni_model()
            return

        if self.trvale['probuzeno_webem'] and not self.fronta and s['zatez'] < 1.5:
            klid = ted() - max(self.naposledy_dotaz, self.online_od)
            if klid > NECINNOST or not self.v_hodinach():
                LOG.info('vypínám PC, nikdo ho nepoužívá')
                self.zadano_vypnuti = True
                self.stav = 'vypina'
                await self.pc.vypni_pc()
                return

        if ted() - self.naposledy_obsazeno < KLID:
            self.stav = 'zaneprazdnen'
            return
        if s['model'] == 'active' and await self.nacti_info():
            self.stav = 'pripraveno'
            return
        self.stav = 'nacita'
        if s['model'] not in ('active', 'activating'):
            await self.pc.zapni_model()

    def krok_offline(self):
        self.vypadky += 1
        if self.trvale['bylo_online']:
            if self.vypadky < 2:            # jeden výpadek sítě ještě není vypnutí
                return
            if not self.zadano_vypnuti:
                self.trvale['vypnuto'] = ted()
            self.trvale.update(bylo_online=False, probuzeno_webem=False)
            self.uloz()
            LOG.info('PC je offline')
        b = self.trvale['buzeni']
        ceka = self.trvale['probuzeno_webem'] and b and ted() - b[-1] < START_LIMIT
        if not ceka and self.trvale['probuzeno_webem']:
            LOG.warning('PC po probuzení nenaběhlo')
            self.trvale['probuzeno_webem'] = False
            self.uloz()
        self.zadano_vypnuti = False
        self.online_od = 0.0
        self.stav = 'startuje' if ceka else 'vypnuto'

    async def nacti_info(self):
        try:
            async with self.sit.get(self.pc.URL + '/api/info', timeout=ClientTimeout(total=4)) as r:
                self.info = await r.json()
                return r.status == 200
        except (ClientError, asyncio.TimeoutError, ValueError):
            return False

    async def hlidej(self):
        while True:
            try:
                await self.krok()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                LOG.exception('kontrola PC selhala')
            async with self.posun:          # čekající dotazy ať si všimnou změny stavu
                self.posun.notify_all()
            await asyncio.sleep(5 if self.stav in ('startuje', 'nacita') else 12)

    def verejny_stav(self):
        duvod = self.proc_nebudit() if self.stav == 'vypnuto' else None
        return {'stav': self.stav, 'fronta': len(self.fronta), 'lze_probudit': self.stav == 'vypnuto' and not duvod,
                'duvod': duvod}

    def dotaz_povolen(self, kdo):
        d = self.dotazy[kdo]
        while d and d[0] < ted() - 3600:
            d.popleft()
        if len(d) >= DOTAZU_HODINA:
            return False
        d.append(ted())
        if len(self.dotazy) > 5000:         # zapomenout staré adresy
            for k in [k for k, v in self.dotazy.items() if not v or v[-1] < ted() - 3600]:
                del self.dotazy[k]
        return True


def adresa(req):
    """Brána poslouchá jen na localhostu za cloudflared, takže hlavičce jde věřit."""
    try:
        ip = ipaddress.ip_address(req.headers.get('CF-Connecting-IP') or req.remote or '127.0.0.1')
    except ValueError:
        return 'neznama'
    return str(ipaddress.ip_network(f'{ip}/64', strict=False)) if ip.version == 6 else str(ip)


def chyba(status, text):
    return web.json_response({'error': text}, status=status)


@web.middleware
async def jen_vlastni_stranka(req, handler):
    puvod = req.headers.get('Origin')
    if req.method == 'POST' and puvod and urlsplit(puvod).netloc != req.host:
        return chyba(403, 'Tohle jde jen z téhle stránky.')
    return await handler(req)


def aplikace(b):
    async def index(_):
        return web.FileResponse(ZDE.parent / 'index.html', headers={'Cache-Control': 'no-cache'})

    async def info_page(_):
        return web.FileResponse(ZDE.parent / 'info.html', headers={'Cache-Control': 'no-cache'})

    async def stav(_):
        return web.json_response(b.verejny_stav(), headers={'Cache-Control': 'no-store'})

    async def probudit(_):
        duvod = await b.probud()
        return web.json_response({**b.verejny_stav(), **({'error': duvod} if duvod else {})},
                                 status=429 if duvod else 202)

    async def info(_):
        return web.json_response(b.info) if b.info else chyba(503, 'Model neběží.')

    async def feedback(req):
        telo = await req.read()
        if b.stav != 'pripraveno':
            return chyba(503, 'Model neběží.')
        async with b.sit.post(b.pc.URL + '/api/feedback', data=telo, headers={'Content-Type': 'application/json'},
                              timeout=ClientTimeout(total=10)) as r:
            return web.Response(body=await r.read(), status=r.status, content_type='application/json')

    async def generate(req):
        telo = await req.read()
        if b.stav != 'pripraveno':
            return chyba(503, 'Model teď neběží.')
        kdo = adresa(req)
        if any(k == kdo for k, _ in b.fronta):
            return chyba(429, 'Počkej, až se dopíše tvoje předchozí odpověď.')
        if len(b.fronta) > MAX_FRONTA:
            return chyba(429, 'Fronta je plná, zkus to za chvíli.')
        if not b.dotaz_povolen(kdo):
            return chyba(429, 'Na tuhle hodinu už máš dotazů dost.')
        listek = (kdo, object())
        b.fronta.append(listek)             # bez await mezi kontrolou a zařazením
        out = web.StreamResponse(headers={'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store',
                                          'X-Accel-Buffering': 'no'})

        async def posli(d):
            await out.write(f'data: {json.dumps(d, ensure_ascii=False)}\n\n'.encode())
        try:
            await out.prepare(req)
            while b.fronta[0] is not listek:
                await posli({'fronta': b.fronta.index(listek)})
                async with b.posun:
                    try:
                        await asyncio.wait_for(b.posun.wait(), 10)
                    except asyncio.TimeoutError:
                        pass
                if b.stav != 'pripraveno':
                    break
            if b.stav != 'pripraveno':
                await posli({'error': 'Počítač mezitím dostal jinou práci.'})
                return out
            b.naposledy_dotaz = ted()
            try:
                async with b.sit.post(b.pc.URL + '/api/generate', data=telo,
                                      headers={'Content-Type': 'application/json'},
                                      timeout=ClientTimeout(total=120, sock_read=30)) as r:
                    if r.status != 200:
                        await posli({'error': 'Dotaz je moc dlouhý nebo neplatný.' if r.status == 422
                                     else 'Model dotaz nevzal.'})
                    else:
                        async for kus in r.content.iter_any():
                            await out.write(kus)
            except (ClientError, asyncio.TimeoutError) as e:
                if not req.transport or req.transport.is_closing():
                    raise
                LOG.warning('generování: %r', e)
                await posli({'error': 'Spojení s modelem spadlo.'})
        except ConnectionError:
            pass                            # návštěvník odešel
        finally:
            b.fronta.remove(listek)
            b.naposledy_dotaz = max(b.naposledy_dotaz, ted() if b.stav == 'pripraveno' else 0)
            async with b.posun:
                b.posun.notify_all()
        return out

    async def zivot(_):
        b.sit = ClientSession()
        hlidac = asyncio.create_task(b.hlidej())
        yield
        hlidac.cancel()
        await asyncio.gather(hlidac, return_exceptions=True)
        await b.sit.close()

    app = web.Application(middlewares=[jen_vlastni_stranka], client_max_size=64 * 1024)
    app.cleanup_ctx.append(zivot)
    app.add_routes([web.get('/', index), web.get('/info', info_page), web.get('/api/stav', stav),
                    web.post('/api/probudit', probudit), web.get('/api/info', info),
                    web.post('/api/feedback', feedback), web.post('/api/generate', generate)])
    return app


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format='%(levelname)s %(message)s')
    web.run_app(aplikace(Brana(Pocitac())), host='127.0.0.1', port=int(os.environ.get('BRANA_PORT', 8795)),
                access_log=None, handler_cancellation=True)
