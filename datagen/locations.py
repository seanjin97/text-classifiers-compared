"""Singapore location pools, partitioned by town so that streets, areas and
named places (malls, MRT, hubs, industrial, condos) and postal sectors are
disjoint across train / dev / test.

Town spec: name[/alias]|sector|streets|mall=..|mrt=..|hub=..|ind=..|condo=..
Entries inside a kind are comma separated; aliases within an entry use '/'.
"""
import random

TRAIN_TOWNS = """
Jurong West/JW|64|Jurong West St 41,Jurong West St 52,Jurong West St 81,Jurong West Ave 1,Jurong West Central 3|mall=Jurong Point/JP|mrt=Boon Lay,Pioneer|hub=Jurong West hub/JW hub|ind=Pioneer Industrial Bldg|condo=Parc Oasis
Tampines|52|Tampines St 81,Tampines St 11,Tampines St 45,Tampines Ave 4,Tampines Central 7|mall=Tampines 1/T1,Tampines Mall|mrt=Tampines,Tampines East|hub=Tampines hub|ind=Tampines Biz Centre|condo=Tampines Trilliant
Ang Mo Kio/AMK|56|Ang Mo Kio Ave 3,Ang Mo Kio Ave 10,Ang Mo Kio St 21,Ang Mo Kio St 52|mall=Djitsun Mall|mrt=Ang Mo Kio,Yio Chu Kang|hub=AMK hub|ind=Kebun Baru Ind Bldg|condo=The Panorama
Bedok|46|Bedok North Rd,Bedok North St 3,Bedok South Ave 2,Bedok Reservoir Rd,New Upper Changi Rd|mall=Bedok Mall,Bedok Point|mrt=Bedok,Bedok Reservoir|hub=Bedok hub|ind=Kaki Bukit Techpark|condo=Bayshore Park
Woodlands|73|Woodlands Dr 14,Woodlands Ave 6,Woodlands St 32,Woodlands Ring Rd|mall=Causeway Point|mrt=Woodlands,Admiralty|hub=Woodlands hub|ind=Woodlands Spectrum|condo=The Woodgrove
Yishun|76|Yishun Ave 5,Yishun Ring Rd,Yishun St 22,Yishun St 81|mall=Northpoint City/NP|mrt=Yishun,Khatib|hub=Yishun hub|ind=Yishun Ind Bldg|condo=Watercolours
Bukit Batok|65|Bukit Batok West Ave 6,Bukit Batok St 21,Bukit Batok Central,Bukit Batok East Ave 5|mall=West Mall|mrt=Bukit Batok|hub=BBT hub|ind=Bukit Batok Cres Ind Bldg|condo=Le Wood
Clementi|12|Clementi Ave 3,Clementi Ave 2,Clementi Ave 4,Clementi St 13|mall=Clementi Mall|mrt=Clementi|hub=Clementi hub|ind=Clementi Loop Ind Bldg|condo=Clementi Park
Toa Payoh/TPY|31|Toa Payoh Lor 1,Toa Payoh Lor 5,Toa Payoh Central,Toa Payoh North|mall=Toa Payoh HDB Hub|mrt=Toa Payoh,Braddell|hub=TPY hub|ind=Toa Payoh Ind Park|condo=Trevista
Bishan|57|Bishan St 22,Bishan St 12,Bishan St 23|mall=Junction 8|mrt=Bishan|hub=Bishan hub|ind=Bishan Ind Bldg|condo=Sky Habitat
Hougang|53|Hougang Ave 8,Hougang St 91,Hougang Ave 1,Hougang St 52|mall=Hougang Mall,Heartland Mall|mrt=Hougang,Kovan|hub=Hougang hub|ind=Hougang Ind Bldg|condo=Kovan Residences
Choa Chu Kang/CCK|68|Choa Chu Kang Ave 3,Choa Chu Kang St 51,Choa Chu Kang Cres,Choa Chu Kang Loop|mall=Lot One|mrt=Choa Chu Kang|hub=CCK hub|ind=Choa Chu Kang Way Ind Bldg|condo=Yew Mei Green
Pasir Ris|51|Pasir Ris Dr 3,Pasir Ris St 71,Pasir Ris Dr 6,Pasir Ris Central|mall=White Sands|mrt=Pasir Ris|hub=Pasir Ris hub|ind=Pasir Ris Ind Bldg|condo=Pasir Ris 8
Queenstown|14|Commonwealth Cres,Stirling Rd,Margaret Dr,Holland Close|mall=Queensway Shopping Centre|mrt=Queenstown,Commonwealth|hub=Queenstown hub|ind=Queenstown Ind Bldg|condo=Queens Peak
Geylang|38|Geylang Bahru,Geylang East Ave 1,Geylang Lor 3,Sims Ave|mall=Joo Chiat Complex|mrt=Aljunied|hub=Geylang hub|ind=Geylang Ind Bldg|condo=Sims Urban Oasis
Serangoon|55|Serangoon Ave 2,Serangoon North Ave 1,Serangoon Central,Serangoon Ave 3|mall=NEX|mrt=Serangoon,Lorong Chuan|hub=Serangoon hub|ind=Serangoon North Ind Bldg|condo=Serangoon Verdure
Sembawang|75|Sembawang Dr,Sembawang Cres,Canberra Rd,Canberra Link|mall=Sun Plaza|mrt=Sembawang,Canberra|hub=Sembawang hub|ind=Sembawang Ind Bldg|condo=Canberra Crest
Bukit Panjang/BP|67|Bukit Panjang Ring Rd,Jelapang Rd,Senja Rd,Fajar Rd|mall=Hillion Mall|mrt=Bukit Panjang,Cashew|hub=BP hub|ind=Bukit Panjang Ind Bldg|condo=Segar Grove
Marine Parade|44|Marine Parade Central,Marine Cres,Marine Dr,Marine Terrace|mall=Parkway Parade|mrt=Marine Parade|hub=MP hub|ind=Marine Ind Bldg|condo=Marine Blue
Kallang|33|Kallang Bahru,Bendemeer Rd,Whampoa West,Boon Keng Rd|mall=Kallang Wave|mrt=Kallang,Bendemeer|hub=Kallang hub|ind=Kallang Way Ind Bldg|condo=Park Infinia
""".strip().splitlines()

DEV_TOWNS = """
Punggol|82|Punggol Field,Punggol Central,Punggol Dr,Punggol Walk|mall=Waterway Point|mrt=Punggol,Coral Edge|hub=Punggol hub|ind=Punggol Ind Bldg|condo=Watertown Residences
Jurong East/JE|60|Jurong East St 13,Jurong East Ave 1,Toh Guan Rd,Jurong Gateway Rd|mall=JEM,Westgate|mrt=Jurong East,Chinese Garden|hub=JE hub|ind=Toh Guan Ind Bldg|condo=Lakeside Residences
Bukit Merah|15|Bukit Merah View,Jalan Bukit Merah,Redhill Rd,Lengkok Bahru|mall=Tiong Bahru Plaza|mrt=Redhill,Tiong Bahru|hub=Redhill hub|ind=Henderson Ind Park|condo=Henderson Crest
Tuas|63|Tuas South Ave 1,Tuas Ave 11,Tuas View Link,Tuas Bay Dr|mall=Tuas Link Plaza|mrt=Tuas Link|hub=Tuas hub|ind=Tuas Mega Bldg|condo=Tuas Dormitory
""".strip().splitlines()

TEST_TOWNS = """
Sengkang/SK|54|Sengkang East Way,Sengkang West Ave,Sengkang Central,Fernvale Rd,Anchorvale Rd|mall=Compass One,Buangkok Square|mrt=Sengkang,Buangkok|hub=SK hub|ind=Buangkok Ind Bldg|condo=Rivervale Crest
Changi|48|Changi South Ave 2,Changi Village Rd,Upper Changi Rd East,Changi Business Park Cres|mall=Changi City Point,Jewel|mrt=Expo,Changi Airport|hub=Changi hub|ind=Changi Biz Centre|condo=Changi Court
Paya Lebar/PL|40|Paya Lebar Way,Ubi Ave 1,Eunos Cres,Kaki Bukit Ave 1|mall=Paya Lebar Quarter/PLQ|mrt=Paya Lebar,Eunos,Kembangan|hub=PL hub|ind=Ubi Techpark|condo=Parc Esta
Buona Vista|13|Ghim Moh Rd,Holland Dr,Dover Rd,Dover Cres|mall=The Star Vista|mrt=Buona Vista,Dover|hub=Buona Vista hub|ind=Ayer Rajah Ind Bldg|condo=Dover Parkview
""".strip().splitlines()

KINDS = ("hdb", "postal", "mall", "mrt", "hub", "ind", "condo", "area")
KIND_W = (0.36, 0.10, 0.10, 0.10, 0.10, 0.08, 0.08, 0.08)


def _parse(lines):
    towns = []
    for ln in lines:
        parts = ln.split("|")
        t = {"names": parts[0].split("/"), "sector": parts[1],
             "streets": parts[2].split(","), "places": {}}
        for p in parts[3:]:
            k, v = p.split("=", 1)
            t["places"][k] = [e.split("/") for e in v.split(",")]
        towns.append(t)
    return towns


class LocPool:
    def __init__(self, lines):
        self.towns = _parse(lines)
        self.streets = [s for t in self.towns for s in t["streets"]]
        self.sectors = [t["sector"] for t in self.towns]
        self.places = {k: [e for t in self.towns for e in t["places"].get(k, [])]
                       for k in ("mall", "mrt", "hub", "ind", "condo")}
        self.areas = [t["names"] for t in self.towns]

    def bases(self):
        return ({("street", s) for s in self.streets}
                | {("sector", s) for s in self.sectors}
                | {(k, e[0]) for k, v in self.places.items() for e in v}
                | {("area", a[0]) for a in self.areas})

    @staticmethod
    def _unit(rng, p, fmt):
        if rng.random() < p:
            return " " + fmt(rng)
        return ""

    def gen(self, rng):
        """Return (location text as written, base key)."""
        kind = rng.choices(KINDS, KIND_W)[0]
        low = rng.random() < 0.35
        if kind == "hdb":
            st = rng.choice(self.streets)
            if rng.random() < 0.12:
                st_w = st.replace(" St ", " Street ").replace(" Ave ", " Avenue ").replace(" Rd", " Road")
            else:
                st_w = st
            n = str(rng.randint(1, 999)) + (rng.choice("ABC") if rng.random() < 0.08 else "")
            form = rng.choices(["blk {n} {s}", "Blk {n} {s}", "{n} {s}", "blk{n} {s}"], [5, 3, 1.5, 0.5])[0]
            txt = form.format(n=n, s=st_w)
            txt += self._unit(rng, 0.25, lambda r: "#%02d-%03d" % (r.randint(2, 30), r.randint(1, 600)))
            base = ("street", st)
        elif kind == "postal":
            sec = rng.choice(self.sectors)
            code = "%s%04d" % (sec, rng.randint(0, 9999))
            txt = rng.choice(["S%s", "Singapore %s", "S%s"]) % code
            base = ("sector", sec)
        elif kind == "area":
            names = rng.choice(self.areas)
            txt = rng.choice(names)
            base = ("area", names[0])
        else:
            ent = rng.choice(self.places[kind])
            name = rng.choice(ent)
            if kind == "mrt":
                txt = name + rng.choice([" MRT", " MRT", " mrt", " MRT stn", " stn"])
            else:
                txt = name
            if kind == "condo":
                txt += self._unit(rng, 0.4, lambda r: "#%02d-%02d" % (r.randint(2, 25), r.randint(1, 40)))
            elif kind == "ind":
                txt += self._unit(rng, 0.4, lambda r: "#%02d-%02d" % (r.randint(1, 8), r.randint(1, 60)))
            elif kind == "mall":
                txt += self._unit(rng, 0.15, lambda r: "#%s-%02d" % (r.choice(["01", "02", "B1"]), r.randint(1, 80)))
            base = (kind, ent[0])
        if low:
            txt = txt.lower()
        return txt, base


def build_pools():
    pools = {"train": LocPool(TRAIN_TOWNS), "dev": LocPool(DEV_TOWNS), "test": LocPool(TEST_TOWNS)}
    names = list(pools)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (pools[a].bases() & pools[b].bases()), (a, b)
            assert not set(pools[a].sectors) & set(pools[b].sectors)
    return pools


def street_count():
    return len(LocPool(TRAIN_TOWNS).streets) + len(LocPool(DEV_TOWNS).streets) + len(LocPool(TEST_TOWNS).streets)
