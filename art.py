"""art.py — original SVG illustrations for the fictional Agent Bank prototype (no external images)."""
import base64

NAVY, BLUE, ORANGE, BEIGE, SKY = "#14213d", "#2f6fa8", "#e08a3c", "#f4f1ea", "#d7e6f3"


def uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def card(last4="0000", holder="AGENT CLASSIC", w=340):
    return uri(f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 340 214' width='{w}'>
<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='{NAVY}'/><stop offset='1' stop-color='{BLUE}'/></linearGradient></defs>
<rect width='340' height='214' rx='18' fill='url(#g)'/>
<circle cx='300' cy='-10' r='120' fill='white' opacity='.06'/><circle cx='-20' cy='230' r='110' fill='white' opacity='.05'/>
<rect x='24' y='24' width='34' height='34' rx='8' fill='{ORANGE}'/><text x='41' y='47' font-family='Arial' font-weight='700' font-size='15' fill='{NAVY}' text-anchor='middle'>AB</text>
<text x='68' y='47' font-family='Arial' font-weight='700' font-size='16' fill='white'>Agent Bank</text>
<rect x='24' y='86' width='44' height='32' rx='6' fill='#e9c46a'/><path d='M24 102h44M46 86v32' stroke='#b8923a' stroke-width='1.5'/>
<text x='24' y='156' font-family='Courier New' font-size='21' fill='white' letter-spacing='2'>•••• •••• •••• {last4}</text>
<text x='24' y='190' font-family='Arial' font-size='12' fill='white' opacity='.85'>{holder}</text>
<circle cx='286' cy='182' r='14' fill='{ORANGE}' opacity='.9'/><circle cx='304' cy='182' r='14' fill='#f2a65a' opacity='.8'/>
</svg>""")


def hero_login():
    return uri(f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 520 420'>
<rect width='520' height='420' rx='22' fill='{NAVY}'/>
<circle cx='430' cy='60' r='140' fill='{BLUE}' opacity='.35'/><circle cx='60' cy='400' r='120' fill='{BLUE}' opacity='.25'/>
<g transform='translate(70,120) rotate(-8)'><rect width='250' height='158' rx='16' fill='{BLUE}'/>
<rect x='18' y='18' width='28' height='28' rx='7' fill='{ORANGE}'/><rect x='18' y='70' width='36' height='26' rx='5' fill='#e9c46a'/>
<rect x='18' y='118' width='150' height='10' rx='5' fill='white' opacity='.7'/></g>
<g transform='translate(270,90)'><rect width='150' height='260' rx='24' fill='white'/><rect x='12' y='26' width='126' height='206' rx='10' fill='{BEIGE}'/>
<rect x='24' y='42' width='70' height='10' rx='5' fill='{NAVY}'/><rect x='24' y='62' width='100' height='8' rx='4' fill='#b9c0cc'/>
<rect x='24' y='90' width='102' height='46' rx='8' fill='white'/><rect x='34' y='102' width='50' height='8' rx='4' fill='{BLUE}'/><rect x='34' y='118' width='76' height='7' rx='3' fill='#b9c0cc'/>
<rect x='24' y='146' width='102' height='46' rx='8' fill='white'/><circle cx='42' cy='169' r='9' fill='{ORANGE}'/><rect x='58' y='160' width='56' height='7' rx='3' fill='{NAVY}'/><rect x='58' y='173' width='44' height='6' rx='3' fill='#b9c0cc'/>
<rect x='45' y='240' width='60' height='6' rx='3' fill='#d9d6ce'/></g>
<g transform='translate(390,300)'><path d='M40 0 L78 14 V42 C78 66 60 82 40 90 C20 82 2 66 2 42 V14 Z' fill='{ORANGE}'/>
<path d='M24 44 l12 12 l22 -24' stroke='{NAVY}' stroke-width='7' fill='none' stroke-linecap='round' stroke-linejoin='round'/></g>
<text x='40' y='58' font-family='Arial' font-size='26' font-weight='700' fill='white'>Banking that explains itself.</text>
<text x='40' y='86' font-family='Arial' font-size='15' fill='white' opacity='.75'>Clear reasons for every credit decision.</text>
</svg>""")


def banner():
    return uri(f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1100 200'>
<rect width='1100' height='200' rx='18' fill='{BEIGE}'/>
<circle cx='1000' cy='30' r='150' fill='{SKY}'/><circle cx='860' cy='210' r='90' fill='#f6dcc4'/>
<g transform='translate(820,40)'><rect width='170' height='108' rx='12' fill='{NAVY}'/><rect x='14' y='14' width='22' height='22' rx='5' fill='{ORANGE}'/>
<rect x='14' y='52' width='28' height='20' rx='4' fill='#e9c46a'/><rect x='14' y='84' width='100' height='8' rx='4' fill='white' opacity='.7'/></g>
<g transform='translate(960,92)'><circle r='34' fill='white'/><path d='M-14 2 l10 10 l20 -22' stroke='{BLUE}' stroke-width='7' fill='none' stroke-linecap='round' stroke-linejoin='round'/></g>
<text x='40' y='82' font-family='Arial' font-size='30' font-weight='700' fill='{NAVY}'>Your money, clearly explained.</text>
<text x='40' y='118' font-family='Arial' font-size='17' fill='#3d4a63'>Every credit decision at Agent Bank comes with the reasons behind it</text>
<text x='40' y='142' font-family='Arial' font-size='17' fill='#3d4a63'>and a person you can ask to review it.</text>
</svg>""")


def icon(kind, color=BLUE):
    paths = {
        "pay": "<rect x='6' y='12' width='36' height='24' rx='4' fill='none' stroke='C' stroke-width='3'/><path d='M6 20h36' stroke='C' stroke-width='3'/>",
        "limit": "<path d='M8 36 L20 24 L28 30 L40 14' stroke='C' stroke-width='3.5' fill='none' stroke-linecap='round'/><path d='M32 14h8v8' stroke='C' stroke-width='3.5' fill='none'/>",
        "doc": "<path d='M14 6h14l8 8v28H14z' fill='none' stroke='C' stroke-width='3'/><path d='M19 24h12M19 31h12' stroke='C' stroke-width='3'/>",
        "lock": "<rect x='12' y='22' width='24' height='18' rx='3' fill='none' stroke='C' stroke-width='3'/><path d='M17 22v-6a7 7 0 0 1 14 0v6' fill='none' stroke='C' stroke-width='3'/>",
        "mail": "<rect x='6' y='12' width='36' height='24' rx='3' fill='none' stroke='C' stroke-width='3'/><path d='M6 14l18 13 18-13' fill='none' stroke='C' stroke-width='3'/>",
        "help": "<circle cx='24' cy='24' r='16' fill='none' stroke='C' stroke-width='3'/><path d='M19 19a5 5 0 1 1 7 5c-2 1-2 2-2 4' fill='none' stroke='C' stroke-width='3'/><circle cx='24' cy='33' r='2' fill='C'/>",
    }[kind].replace("C", color)
    return uri(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' width='34'>{paths}</svg>")
