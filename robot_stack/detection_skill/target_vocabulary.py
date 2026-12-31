"""Plain object-name validation; no model, network or device access."""
import re
ALIASES={'병':'bottle','물병':'bottle','캔':'can','컵':'cup','비닐봉지':'plastic bag','종이':'paper','상자':'cardboard box','종이상자':'cardboard box','지갑':'wallet','휴대전화':'cell phone','휴대폰':'cell phone','핸드폰':'cell phone','열쇠':'keys','선스틱':'sunscreen stick','화장품 용기':'cosmetic container','페트병':'plastic bottle','마스크':'face mask','쓰레기':'trash'}
def normalize(value):
    if isinstance(value,str):
        if len(value)>1600:raise ValueError('탐지 대상 입력은 1600자 이내로 적어 주세요.')
        values=re.split(r'[,;\n]',value)
    elif isinstance(value,list):values=value
    else:raise ValueError('쉼표로 구분한 물체 이름이 필요합니다.')
    if len(values)>24:raise ValueError('탐지 대상은 최대 24개입니다.')
    result=[]
    for value in values:
        if not isinstance(value,str):raise ValueError('물체 이름은 문자열이어야 합니다.')
        name=' '.join(value.strip().lower().split())
        if not name:continue
        name=ALIASES.get(name,name)
        if not re.fullmatch(r"[a-z0-9][a-z0-9 '/-]{0,63}",name):raise ValueError('물체 이름을 영어로 적어 주세요. 병·캔·컵 등 기본 한글 이름은 자동 변환합니다.')
        if name not in result:result.append(name)
    if not result:raise ValueError('탐지할 물체를 한 개 이상 입력하세요.')
    return result
