"""Read an uncompressed, strip-organized complex Int16 Sentinel-1 SLC window."""
import argparse, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.io import savemat
import tifffile

def read_slc(tiff,xml,row,col):
    tiff=Path(tiff);xml=Path(xml)
    if tiff.stem.lower()!=xml.stem.lower():raise ValueError('SLC TIFF 与标注 XML 文件名不匹配。')
    root=ET.parse(xml).getroot()
    def pick(tag):
        t=root.find('.//{*}'+tag)
        return t.text if t is not None else ''
    meta={tag:pick(tag) for tag in ['missionId','productType','polarisation','mode','swath','startTime',
          'absoluteOrbitNumber','numberOfLines','numberOfSamples','rangePixelSpacing','azimuthPixelSpacing',
          'rangeSamplingRate','radarFrequency','azimuthTimeInterval','pass']}
    meta.update(file=tiff.name,row_start_1=row,col_start_1=col,shape=[512,512],row_axis='azimuth',col_axis='range')
    h,w=int(meta['numberOfLines']),int(meta['numberOfSamples'])
    if row<1 or col<1 or row+511>h or col+511>w:raise ValueError('所选 512 像素窗口超出产品边界。')
    out=np.empty((512,512),np.complex64)
    with tifffile.TiffFile(tiff) as t:
        p=t.pages[0]
        if (p.imagelength,p.imagewidth)!=(h,w):raise ValueError('TIFF 与标注尺寸不符。')
        if p.is_tiled or int(p.compression)!=1 or int(p.sampleformat)!=5 or p.bitspersample!=32:
            raise ValueError('仅支持未压缩、按条带写入的复数 Int16 SLC。')
        with tiff.open('rb') as f:
            for j in range(512):
                s,idx=divmod(row-1+j,p.rowsperstrip)
                offset=4*(idx*w+col-1)
                if offset+2048>p.databytecounts[s]:raise ValueError('条带字节数不足。')
                f.seek(p.dataoffsets[s]+offset)
                a=np.frombuffer(f.read(2048),dtype=t.byteorder+'i2')
                out[j]=a[::2]+1j*a[1::2]
    return out,meta

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tiff');ap.add_argument('xml');ap.add_argument('row',type=int);ap.add_argument('col',type=int)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    a,meta=read_slc(args.tiff,args.xml,args.row,args.col)
    savemat(args.out,{'roi_complex':a,'params':meta})
    args.out.with_suffix('.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
