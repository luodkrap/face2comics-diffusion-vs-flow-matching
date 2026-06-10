#!/usr/bin/env python3
"""최종 논문 docx 가독성 후처리 (build-final-paper.sh 의 마지막 단계).

적용 내용:
  1) 본문 폰트 = 맑은 고딕 / 크기 10pt(sz=20)  — styles.xml docDefaults
  2) 줄간격 1.0 + 문단 뒤 간격 10pt           — styles.xml docDefaults (문단 구분 명확)
  3) 제목·헤딩 폰트도 맑은 고딕               — theme1.xml major/minor
  4) 그림(이미지)·캡션·표 가운데 정렬          — document.xml

사용법: python3 style-docx.py <대상.docx>   (대상 docx 를 제자리 수정)
"""
import zipfile, re, os, sys

FONT_LAT = "Malgun Gothic"
FONT_EA = "맑은 고딕"


def patch_styles(xml: str) -> str:
    def fix_defaults(m):
        b = m.group(0)
        b = re.sub(
            r"<w:rFonts\b[^>]*/>",
            f'<w:rFonts w:ascii="{FONT_LAT}" w:hAnsi="{FONT_LAT}" '
            f'w:cs="{FONT_LAT}" w:eastAsia="{FONT_EA}" />',
            b, count=1)
        b = re.sub(r'<w:sz w:val="\d+"\s*/>', '<w:sz w:val="20" />', b, count=1)
        b = re.sub(r'<w:szCs w:val="\d+"\s*/>', '<w:szCs w:val="20" />', b, count=1)
        # 줄간격 1.0(line=240) + 문단 뒤 10pt(after=200) → 문단 구분 명확
        spacing = ('<w:spacing w:before="0" w:after="200" '
                   'w:line="240" w:lineRule="auto" />')
        if "<w:spacing" in b:
            b = re.sub(r"<w:spacing\b[^>]*/>", spacing, b, count=1)
        else:
            b = b.replace("<w:pPr>", "<w:pPr>" + spacing, 1)
        return b
    return re.sub(r"<w:docDefaults>.*?</w:docDefaults>", fix_defaults,
                  xml, flags=re.S, count=1)


def patch_theme(xml: str) -> str:
    def fix_font(m):
        b = m.group(0)
        b = re.sub(r'<a:latin typeface="[^"]*"',
                   f'<a:latin typeface="{FONT_LAT}"', b, count=1)
        if "<a:ea typeface=" in b:
            b = re.sub(r'<a:ea typeface="[^"]*"',
                       f'<a:ea typeface="{FONT_EA}"', b, count=1)
        return b
    xml = re.sub(r"<a:majorFont>.*?</a:majorFont>", fix_font, xml, flags=re.S, count=1)
    xml = re.sub(r"<a:minorFont>.*?</a:minorFont>", fix_font, xml, flags=re.S, count=1)
    return xml


def _add_jc(seg: str) -> str:
    head = seg.split("</w:pPr>", 1)[0] if "</w:pPr>" in seg else ""
    if "<w:jc " in head:
        return seg
    if "<w:pPr>" in seg or "<w:pPr " in seg:
        return seg.replace("</w:pPr>", '<w:jc w:val="center" /></w:pPr>', 1)
    return re.sub(r"(<w:p\b[^>]*>)",
                  r'\1<w:pPr><w:jc w:val="center" /></w:pPr>', seg, count=1)


def _text_of(seg: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", seg, re.S))


def _is_bold(seg: str) -> bool:
    return ("<w:b/>" in seg) or ("<w:b " in seg) or ("<w:b>" in seg)


def _is_caption(seg: str) -> bool:
    # 캡션 = 굵게 + 텍스트가 "[그림" 또는 "표"로 시작 (본문 참조 문장은 굵지 않아 제외)
    if not _is_bold(seg):
        return False
    t = _text_of(seg).lstrip()
    return t.startswith("[그림") or t.startswith("표")


def patch_document(xml: str) -> str:
    # 문단은 중첩되지 않으므로 비탐욕 매칭이 안전 (표 내부 셀 문단도 개별 매칭)
    def repl_p(m):
        seg = m.group(0)
        if "<w:drawing>" in seg or _is_caption(seg):
            return _add_jc(seg)
        return seg
    xml = re.sub(r"<w:p\b.*?</w:p>", repl_p, xml, flags=re.S)

    # 표: tblPr 의 tblW 뒤에 jc 삽입(스키마 순서 준수). 셀(tcW)은 건드리지 않음
    def repl_tblpr(m):
        b = m.group(0)
        if "<w:jc " in b:
            return b
        return re.sub(r"(<w:tblW\b[^>]*/>)",
                      r'\1<w:jc w:val="center" />', b, count=1)
    xml = re.sub(r"<w:tblPr>.*?</w:tblPr>", repl_tblpr, xml, flags=re.S)
    return xml


def main(path: str):
    tmp = path + ".tmp"
    with zipfile.ZipFile(path, "r") as zin, \
         zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                data = patch_styles(data.decode("utf-8")).encode("utf-8")
            elif item.filename == "word/document.xml":
                data = patch_document(data.decode("utf-8")).encode("utf-8")
            elif item.filename == "word/theme/theme1.xml":
                data = patch_theme(data.decode("utf-8")).encode("utf-8")
            zout.writestr(item, data)
    os.replace(tmp, path)
    print("스타일 후처리 완료:", path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 style-docx.py <대상.docx>")
    main(sys.argv[1])
