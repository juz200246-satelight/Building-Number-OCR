"""Small helpers that emit DrawingML shapes in the deck's existing style
(Arial, navy 2F5496 headings, EEF3FB cards with C5D5EE border, 4472C4 accents)."""
from xml.sax.saxutils import escape

EMU = 914400
NAVY, INK, MUTED, CARD, BORDER, BLUE = "2F5496", "1F1F1F", "595959", "EEF3FB", "C5D5EE", "4472C4"

_id = [900]


def nid():
    _id[0] += 1
    return _id[0]


def e(v):
    return int(round(v * EMU))


def run(text, sz=11, bold=False, color=INK, italic=False):
    return (f'<a:r><a:rPr lang="en-US" sz="{int(sz*100)}" b="{1 if bold else 0}" i="{1 if italic else 0}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/><a:sym typeface="Arial"/></a:rPr>'
            f'<a:t>{escape(text)}</a:t></a:r>')


def para(runs, algn="l", space_after=0, bullet=False, line=100, indent_in=0.16):
    if isinstance(runs, str) and not runs.startswith("<a:r>"):
        runs = run(runs)
    elif isinstance(runs, list):
        runs = "".join(runs)
    bu = (f'<a:buClr><a:srgbClr val="{NAVY}"/></a:buClr><a:buSzPct val="100000"/><a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>'
          if bullet else '<a:buNone/>')
    ind = f' marL="{e(indent_in)}" indent="-{e(indent_in)}"' if bullet else ' marL="0" indent="0"'
    return (f'<a:p><a:pPr algn="{algn}"{ind}><a:lnSpc><a:spcPct val="{line*1000}"/></a:lnSpc>'
            f'<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="{int(space_after*100)}"/></a:spcAft>{bu}</a:pPr>{runs}</a:p>')


def textbox(x, y, w, h, paras, name, anchor="t", fill=None, border=None, inset=0.0, geom="rect"):
    sid = nid()
    if isinstance(paras, str):
        paras = [paras]
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    ln_xml = (f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>' if border
              else '<a:ln><a:noFill/></a:ln>')
    ins = e(inset)
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{fill_xml}{ln_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{ins}" tIns="{ins}" rIns="{ins}" bIns="{ins}" anchor="{anchor}" anchorCtr="0">'
            f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')


def rect(x, y, w, h, name, fill=CARD, border=BORDER, geom="rect"):
    sid = nid()
    ln_xml = (f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>' if border
              else '<a:ln><a:noFill/></a:ln>')
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>{ln_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')


def arrow(x, y, w, h, name, color=BLUE):
    return rect(x, y, w, h, name, fill=color, border=None, geom="chevron")


def pic(x, y, w, h, rid, name, descr):
    sid = nid()
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)}" descr="{escape(descr)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln w="6350"><a:solidFill><a:srgbClr val="{BORDER}"/></a:solidFill></a:ln></p:spPr></p:pic>')


def fit(img_w, img_h, box_w, box_h):
    """Largest size with the image's aspect ratio inside box; returns (w, h)."""
    r = img_w / img_h
    if box_w / box_h > r:
        return box_h * r, box_h
    return box_w, box_w / r


def _ln(tag, color=BORDER):
    return (f'<a:{tag} w="9525" cap="flat" cmpd="sng"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:prstDash val="solid"/><a:round/><a:headEnd type="none" w="sm" len="sm"/><a:tailEnd type="none" w="sm" len="sm"/></a:{tag}>')


def table(x, y, col_w, row_h, rows, name, sz=10.5, header_fill=NAVY, highlight=None):
    """rows[0] is the header. highlight: set of row indexes with light-blue fill and bold text."""
    sid = nid()
    highlight = highlight or set()
    grid = "".join(f'<a:gridCol w="{e(w)}"/>' for w in col_w)
    trs = []
    for ri, row in enumerate(rows):
        tcs = []
        for ci, cell in enumerate(row):
            hdr = ri == 0
            fill = header_fill if hdr else ("DCE6F5" if ri in highlight else "FFFFFF")
            color = "FFFFFF" if hdr else INK
            bold = hdr or ri in highlight
            tcs.append(f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>'
                       f'{para(run(cell, sz, bold, color), "l" if ci == 0 else "ctr")}</a:txBody>'
                       f'<a:tcPr marL="68575" marR="68575" marT="0" marB="0" anchor="ctr">'
                       f'{_ln("lnL")}{_ln("lnR")}{_ln("lnT")}{_ln("lnB")}<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>')
        trs.append(f'<a:tr h="{e(row_h)}">{"".join(tcs)}</a:tr>')
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvGraphicFramePr>'
            f'<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(sum(col_w))}" cy="{e(row_h*len(rows))}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl>'
            f'<a:tblPr firstRow="1" bandRow="0"><a:noFill/></a:tblPr><a:tblGrid>{grid}</a:tblGrid>{"".join(trs)}</a:tbl>'
            f'</a:graphicData></a:graphic></p:graphicFrame>')


def set_notes(D, slide_name, text):
    import re
    from pathlib import Path
    rels = (Path(D) / "ppt/slides/_rels" / f"{slide_name}.rels").read_text(encoding="utf-8")
    nf = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', rels).group(1)
    p = Path(D) / "ppt/notesSlides" / nf
    n = p.read_text(encoding="utf-8")
    ph = re.search(r'(<p:sp>(?:(?!</p:sp>).)*?type="body".*?</p:sp>)', n, re.S).group(1)
    paras_xml = "".join(f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(t)}</a:t></a:r></a:p>' for t in text.split("\n"))
    new = re.sub(r'<p:txBody>.*</p:txBody>', '<p:txBody><a:bodyPr/><a:lstStyle/>' + paras_xml + '</p:txBody>', ph, flags=re.S)
    p.write_text(n.replace(ph, new), encoding="utf-8")


def add_image_rels(D, slide_name, files):
    """files: list of (src_path, media_name). Returns rIds in order."""
    import shutil
    from pathlib import Path
    rp = Path(D) / "ppt/slides/_rels" / f"{slide_name}.rels"
    r = rp.read_text(encoding="utf-8")
    ids = []
    for k, (src, mname) in enumerate(files):
        shutil.copy(src, Path(D) / "ppt/media" / mname)
        rid = f"rId{200 + k}"
        r = r.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{mname}"/></Relationships>')
        ids.append(rid)
    rp.write_text(r, encoding="utf-8")
    return ids
