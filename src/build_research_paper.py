"""Render the course research manuscript as a two-column research paper PDF.
Uses only archived numerical results and cell images. No model training is performed.
Run from the repository root: python -m src.build_research_paper
"""
from pathlib import Path
import csv
import re
import tempfile
from xml.sax.saxutils import escape

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, KeepTogether, NextPageTemplate, FrameBreak)
from src.final_evaluation import roc_curve_exact

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'documentation/research_paper'
SOURCE = PAPER / 'manuscript.md'
DEST = PAPER / 'Malaria_Cell_Classification_Research_Paper.pdf'
W, H = A4
MARGIN = 43
GUTTER = 18
COL = (W - 2*MARGIN - GUTTER)/2
TOP = 37
BOTTOM = 36
FONT_DIR = Path('C:/Windows/Fonts')
for name, file in [('PaperRegular','times.ttf'),('PaperBold','timesbd.ttf'),('PaperItalic','timesi.ttf'),('PaperBoldItalic','timesbi.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily('PaperRegular', normal='PaperRegular', bold='PaperBold', italic='PaperItalic', boldItalic='PaperBoldItalic')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,
                     'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.2,'savefig.dpi':300})


def figure_diagrams(directory):
    # Compact research diagram: positions and labels follow the actual experimental order.
    fig, ax = plt.subplots(figsize=(3.45,2.58)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
    def box(x,y,w,h,s,fc='#f5f7f9',fs=7.65):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.65,rounding_size=2',facecolor=fc,edgecolor='#535b64',linewidth=.85))
        ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs,linespacing=1.14)
    def arrow(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,color='#535b64',linewidth=.8))
    box(22,82,56,15,'NIH images (27,558)\nPatient IDs + pixel hash audit')
    arrow(50,82,50,73)
    box(2,57,30,15,'Train\n19,255 cells'); box(35,57,30,15,'Validation\n4,155 cells'); box(68,57,30,15,'Locked test\n4,148 cells')
    for x in (17,50,83): arrow(50,76,x,72.5)
    arrow(17,57,17,48); arrow(50,57,50,48)
    box(2,32,64,15,'Train CNNs and select\nMobileNetV3-Small on validation',fc='#e8f0f5')
    arrow(83,57,83,48)
    box(70,32,28,15,'Test metrics\n+ robustness',fc='#e8f0f5',fs=7.3)
    arrow(66,39.5,69.6,39.5)
    arrow(33,32,33,23)
    box(2,3,64,19,'Later validation ablations\nSparse denoising + spatial attention',fc='#f0f4ed',fs=7.4)
    arrow(84,32,84,23)
    box(70,3,28,19,'Grad-CAM\nONNX export',fc='#f0f4ed')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    fig.savefig(directory/'workflow.png',facecolor='white'); plt.close(fig)

    fig,ax=plt.subplots(figsize=(3.45,1.85)); ax.set_xlim(0,100);ax.set_ylim(0,100);ax.axis('off')
    def node(x,y,w,h,txt,fc='#f5f7f9',fs=7.1):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.35,rounding_size=1.7',edgecolor='#535b64',facecolor=fc,linewidth=.8))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,linespacing=1.16)
    def arr(a,b,c,d): ax.add_patch(FancyArrowPatch((a,b),(c,d),arrowstyle='-|>',mutation_scale=8,color='#535b64',linewidth=.8))
    node(1,71,28,24,'Noisy input\n128 × 128 × 3'); node(36,71,28,24,'Encoder\n3 strided convs'); node(71,71,28,24,'Latent tensor\n16 × 16 × 32',fc='#e4efe9')
    arr(29,83,36,83); arr(64,83,71,83); arr(85,71,85,56)
    node(70,29,29,26,'Decoder\n3 transposed\nconvs + RGB conv'); node(36,29,28,26,'Reconstruction\n128 × 128 × 3'); node(1,29,28,26,'Clean target\nReconstruction MSE')
    arr(70,42,64,42); arr(36,42,29,42)
    ax.text(50,10,'Sparse variant: L1 mean activity penalty\non the latent tensor',ha='center',va='center',fontsize=7.4)
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.025)
    fig.savefig(directory/'autoencoder.png',facecolor='white');plt.close(fig)


def figure_roc(directory):
    with (ROOT/'results/phase5/test_predictions.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    y=[int(r['label']) for r in rows]
    fig,ax=plt.subplots(figsize=(3.45,2.43)); inset=ax.inset_axes([.50,.34,.47,.43])
    for name,col,label,c,ls in [('basic_cnn','probability_basic_cnn','Basic CNN','#263e64','-'),
                               ('mobile','probability_mobilenetv3_small','MobileNetV3-S','#2a827b','--'),
                               ('efficient','probability_efficientnet_b0','EfficientNet-B0','#a56535','-.')]:
        x,t,auc=roc_curve_exact(y,[float(r[col]) for r in rows]);
        ax.plot(x,t,c=c,ls=ls,lw=1.55,label=f'{label} ({auc:.4f})');inset.plot(x,t,c=c,ls=ls,lw=1.2)
    ax.plot([0,1],[0,1],color='#a0a0a0',lw=.65,ls=':'); ax.set(xlim=(0,1),ylim=(0,1.01),xlabel='False positive rate',ylabel='True positive rate')
    ax.legend(loc='lower right',frameon=False,fontsize=6.6); ax.grid(alpha=.15,linewidth=.5)
    inset.set(xlim=(0,.12),ylim=(.82,1.005),xticks=[0,.06,.12],yticks=[.85,.92,1.0]);inset.tick_params(labelsize=6.3,pad=1);inset.grid(alpha=.15)
    fig.subplots_adjust(left=.15,bottom=.19,right=.98,top=.97);fig.savefig(directory/'roc.png');plt.close(fig)


def figure_examples(directory):
    source=PillowImage.open(ROOT/'results/research/sparse_denoising/sparse_reconstruction_examples.png').convert('RGB')
    if source.size!=(2240,800): raise ValueError('Unexpected archived reconstruction figure dimensions')
    # Extract only the unchanged image panels of the archived comparison; re-label for paper width.
    xs=(7,380,753,1127); ys=(31,431); sz=360
    fig,axes=plt.subplots(2,4,figsize=(3.45,1.99))
    for i,top in enumerate(ys):
        for j,left in enumerate(xs):
            ax=axes[i,j];ax.imshow(source.crop((left,top,left+sz,top+sz)));ax.axis('off')
            if i==0: ax.set_title(('Clean','Noisy','Ordinary AE','Sparse AE')[j],fontsize=6.9,pad=3)
    fig.subplots_adjust(left=.008,right=.992,top=.89,bottom=.012,wspace=.035,hspace=.07)
    fig.savefig(directory/'recon.png',facecolor='white');plt.close(fig)
    samples=ROOT/'results/phase5/demo_samples';fig,axes=plt.subplots(2,4,figsize=(3.45,2.0))
    for j,(key,label) in enumerate([('demo_uninfected','True neg.'),('demo_parasitized','True pos.'),('false_positive','False pos.'),('false_negative','False neg.')]):
        for i,suffix in enumerate(('', '_gradcam')):
            ax=axes[i,j];ax.imshow(PillowImage.open(samples/f'{key}{suffix}.png'));ax.axis('off')
            if i==0:ax.set_title(label,fontsize=7,pad=3)
    fig.subplots_adjust(left=.008,right=.992,top=.89,bottom=.012,wspace=.035,hspace=.035)
    fig.savefig(directory/'gradcam.png',facecolor='white');plt.close(fig)


def make_pdf(fig_dir):
    lines=SOURCE.read_text(encoding='utf-8-sig').splitlines()
    title=lines[0][2:]; authors=lines[1]; affiliation=lines[2]
    height_title=105
    frame_height=H-TOP-BOTTOM
    def frame(x,y,w,h,name): return Frame(x,y,w,h,id=name,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,showBoundary=0)
    first=[frame(MARGIN,H-TOP-height_title,W-2*MARGIN,height_title,'title'),
           frame(MARGIN,BOTTOM,COL,frame_height-height_title-3,'first-left'),
           frame(MARGIN+COL+GUTTER,BOTTOM,COL,frame_height-height_title-3,'first-right')]
    normal=[frame(MARGIN,BOTTOM,COL,frame_height,'left'),frame(MARGIN+COL+GUTTER,BOTTOM,COL,frame_height,'right')]
    def footer(c,doc):
        c.saveState();c.setFont('PaperRegular',8.5);c.setFillColor(colors.HexColor('#383838'));c.drawCentredString(W/2,19,str(doc.page));c.restoreState()
    doc=BaseDocTemplate(str(DEST),pagesize=A4,leftMargin=MARGIN,rightMargin=MARGIN,topMargin=TOP,bottomMargin=BOTTOM,
                         title=title,author=authors,subject='Neural Networks and Deep Learning research paper',allowSplitting=1)
    doc.addPageTemplates([PageTemplate('first',first,onPage=footer),PageTemplate('body',normal,onPage=footer)])
    S={
        'title':ParagraphStyle('title',fontName='PaperRegular',fontSize=20,leading=23,alignment=TA_CENTER,spaceAfter=8),
        'author':ParagraphStyle('author',fontName='PaperRegular',fontSize=11,leading=13,alignment=TA_CENTER,spaceAfter=4),
        'aff':ParagraphStyle('aff',fontName='PaperItalic',fontSize=9.8,leading=12,alignment=TA_CENTER,spaceAfter=2),
        'body':ParagraphStyle('body',fontName='PaperRegular',fontSize=10.3,leading=12.45,alignment=TA_JUSTIFY,firstLineIndent=9,spaceAfter=4,allowWidows=0,allowOrphans=0),
        'abstract':ParagraphStyle('abstract',fontName='PaperRegular',fontSize=9.6,leading=11.6,alignment=TA_JUSTIFY,spaceAfter=5),
        'h1':ParagraphStyle('h1',fontName='PaperBold',fontSize=10.6,leading=12.8,alignment=TA_CENTER,spaceBefore=8,spaceAfter=5,keepWithNext=1),
        'h2':ParagraphStyle('h2',fontName='PaperItalic',fontSize=10.5,leading=12.7,alignment=TA_LEFT,spaceBefore=6,spaceAfter=4,keepWithNext=1),
        'caption':ParagraphStyle('caption',fontName='PaperRegular',fontSize=8.7,leading=10.4,alignment=TA_LEFT,spaceBefore=4,spaceAfter=6),
        'tablecap':ParagraphStyle('tablecap',fontName='PaperRegular',fontSize=8.4,leading=10,alignment=TA_CENTER,spaceBefore=5,spaceAfter=4,keepWithNext=1),
        'cell':ParagraphStyle('cell',fontName='PaperRegular',fontSize=8.45,leading=10.05,alignment=TA_LEFT),
        'num':ParagraphStyle('num',fontName='PaperRegular',fontSize=8.45,leading=10.05,alignment=TA_RIGHT),
        'th':ParagraphStyle('th',fontName='PaperBold',fontSize=8.3,leading=9.8,alignment=TA_CENTER),
        'ref':ParagraphStyle('ref',fontName='PaperRegular',fontSize=8.8,leading=10.7,alignment=TA_LEFT,leftIndent=17,firstLineIndent=-17,spaceAfter=3,splitLongWords=1),
        'eq':ParagraphStyle('eq',fontName='PaperRegular',fontSize=9.9,leading=13,alignment=TA_CENTER,spaceBefore=3,spaceAfter=5),
    }
    def esc(t): return escape(t.replace('—','-').replace('–','-').replace('−','-'))
    def links(t):
        # Link DOI and URL references without extraneous labels or search metadata.
        escaped=esc(t)
        escaped=re.sub(r'doi: (10\.[\w.]+/[^\s]+?)(?=\.(?: |$)|$)',lambda m:f'doi: <link href="https://doi.org/{m.group(1)}" color="#000000">{m.group(1)}</link>',escaped,flags=re.I)
        escaped=re.sub(r'(?<!["/])https://(?!doi\.org/)([^\s<]+)',lambda m:f'<link href="https://{m.group(1)}" color="#000000">https://{m.group(1)}</link>',escaped)
        return escaped
    story=[Paragraph(esc(title),S['title']),Paragraph(esc(authors),S['author']),Paragraph(esc(affiliation),S['aff']),NextPageTemplate('body'),FrameBreak()]
    mode='body';i=3; coords=0
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if line=='## Abstract':mode='abstract';continue
        if line.startswith('**Index Terms:**'):
            story.append(Paragraph('<b><i>Index Terms:</i></b> '+esc(line.split('**',2)[2].strip()),S['abstract']));mode='body';continue
        if line.startswith('## '):
            text=line[3:]; mode='ref' if text=='REFERENCES' else 'body'
            story.append(Paragraph(esc(text),S['h1']));continue
        if line.startswith('### '):story.append(Paragraph(esc(line[4:]),S['h2']));continue
        if line.startswith('TABLE '):
            caption=line
            table_rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[x.strip() for x in lines[i].strip().strip('|').split('|')]; i+=1
                if not all(re.fullmatch(r':?-+:?',x) for x in row):table_rows.append(row)
            count=len(table_rows[0]);
            if any(len(r)!=count for r in table_rows):raise ValueError('Malformed table '+caption)
            # Make model/condition label wider, leaving exact metrics sufficient space.
            if caption.startswith('TABLE VIII.'):
                widths=[COL*.49,COL*.16,COL*.35]
            elif caption.startswith('TABLE I.'):
                widths=[COL*.22,COL*.22,COL*.23,COL*.17,COL*.16]
            elif count==6:widths=[COL*.265]+[COL*.735/5]*5
            elif count==5:widths=[COL*.32]+[COL*.68/4]*4
            elif count==4:widths=[COL*.40]+[COL*.60/3]*3
            else:widths=[COL/count]*count
            table=[]
            for n,row in enumerate(table_rows):
                table.append([Paragraph(esc(val),S['th'] if n==0 else S['cell'] if j==0 else S['num']) for j,val in enumerate(row)])
            t=Table(table,colWidths=widths,repeatRows=1,hAlign='CENTER')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f0f2f4')),
                                   ('LINEABOVE',(0,0),(-1,0),.6,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),
                                   ('LINEBELOW',(0,-1),(-1,-1),.6,colors.black),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                                   ('LEFTPADDING',(0,0),(-1,-1),2.6),('RIGHTPADDING',(0,0),(-1,-1),2.6),
                                   ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
                                   ('LINEBELOW',(0,1),(-1,-2),.25,colors.HexColor('#d3d7db'))]))
            story.append(KeepTogether([Paragraph(esc(caption),S['tablecap']),t,Spacer(1,6)]));continue
        if line.startswith('FIGURE '):
            name,cap=line[7:].split('. ',1);coords+=1
            ip=fig_dir/(name+'.png')
            img=PillowImage.open(ip);iw,ih=img.size
            photo=Image(str(ip),width=COL,height=COL*ih/iw);photo.hAlign='CENTER'
            story.append(KeepTogether([Spacer(1,3),photo,Paragraph(f'Fig. {coords}. '+esc(cap),S['caption'])]));continue
        if line.startswith('EQUATION '):story.append(Paragraph(esc(line[9:]),S['eq']));continue
        if mode=='abstract':story.append(Paragraph('<b><i>Abstract:</i></b> '+esc(line),S['abstract']));continue
        if mode=='ref':
            if line.startswith('[7]'): story.append(FrameBreak())
            story.append(Paragraph(links(line),S['ref']));continue
        story.append(Paragraph(esc(line),S['body']))
    doc.build(story)
    return DEST


def main():
    with tempfile.TemporaryDirectory(prefix='malaria_paper_') as tmp:
        directory=Path(tmp)
        figure_diagrams(directory);figure_roc(directory);figure_examples(directory)
        path=make_pdf(directory)
    print(path)

if __name__=='__main__':main()
