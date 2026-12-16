"""Extract clean text from the spec docx using ElementTree (handles namespaces)."""
import zipfile
import xml.etree.ElementTree as ET

SRC = r"c:\Users\ASUS\.trae-cn\attachments\93cfadf6-6d0d-4f47-9c4e-236d7d53256c_「尝尝咸淡」RAG 智能问答系统工程规格书（v2.0 · 面向执行 Agent）.docx"
OUT = r"C:\Users\ASUS\Documents\Trae-CN\temp_20261212_02\spec_clean.txt"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

def para_text(p):
    """Collect text runs inside a paragraph in order."""
    parts = []
    for node in p.iter():
        tag = node.tag
        if tag == W + "t":
            parts.append(node.text or "")
        elif tag == W + "tab":
            parts.append("\t")
        elif tag == W + "br":
            parts.append("\n")
    return "".join(parts)

def walk(elem, out):
    """Walk body in document order; emit text per paragraph / table cell."""
    for child in elem:
        tag = child.tag
        if tag == W + "p":
            txt = para_text(child)
            if txt.strip():
                out.append(txt)
        elif tag == W + "tbl":
            # walk rows/cells, each cell's paragraphs on their own line
            for row in child.iter(W + "tr"):
                cells = []
                for tc in row.findall(W + "tc"):
                    cell_lines = []
                    for p in tc.iter(W + "p"):
                        t = para_text(p)
                        if t.strip():
                            cell_lines.append(t.strip())
                    cells.append(" ".join(cell_lines))
                line = " | ".join(c for c in cells if c)
                if line.strip():
                    out.append(line)
        else:
            # recurse into other containers (e.g. sectPr ignored)
            walk(child, out)

def main():
    with zipfile.ZipFile(SRC) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find(W + "body")
    out = []
    walk(body, out)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("lines:", len(out))
    print("saved:", OUT)

if __name__ == "__main__":
    main()
