"""Build a versioned output directory and publish it only after validation succeeds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0]=[str(_Path(__file__).resolve().parents[0]/_d) for _d in ('src','training')]
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
import pandas as pd
from cleaning import clean, require, KEY
from forecasting import forecast
from dashboard import export as export_dashboard

ROOT=Path(__file__).resolve().parent
FILES=['train','test','sample_submission','events_calendar','sku_master','inventory_stockouts','macro_indicators']


def drivers(history, macro, out):
    # Compare changes, reducing spurious correlations between trending level series.
    demand=history.groupby(['Date','Product_Family']).Demand.mean().unstack().diff()
    changes=macro.reindex(demand.index).diff()
    rows=[]
    for lag in range(7):
        for col in changes:
            x=changes[col].shift(lag)
            for family in demand:
                for label,period in [('Early',slice(None,'2022-12')),('Recent',slice('2023-01',None))]:
                    a=x.loc[period]
                    b=demand[family].loc[period]
                    rows.append((family,col,lag,label,int((a.notna()&b.notna()).sum()),a.corr(b)))
    pd.DataFrame(rows,columns=['Product_Family','Indicator','Lag','Period','Pairs','Correlation']).to_csv(out/'drivers.csv',index=False)


def publish(dest,builds):
    """Point outputs at the new build: a symbolic link where allowed, otherwise a copied folder (Windows)."""
    target=ROOT/'outputs'
    link=builds/('link-'+dest.name)
    try:
        link.symlink_to(dest.relative_to(ROOT),target_is_directory=True)
        os.replace(link,target)
        return
    except OSError:
        if link.is_symlink():
            link.unlink()
    copy=builds/('copy-'+dest.name)
    shutil.copytree(dest,copy)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)
    os.replace(copy,target)


def main():
    archives=list(ROOT.glob('data/student_data*.zip'))
    require(len(archives)==1,'Expected one original student_data ZIP')
    builds=ROOT/'runs'
    builds.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=builds) as temp:
        out=Path(temp)
        with zipfile.ZipFile(archives[0]) as archive:
            files={name:pd.read_csv(archive.open('student_data/'+name+'.csv'),keep_default_na=False,low_memory=False) for name in FILES}
        test=files['test']
        require(list(files['sample_submission'].columns)==KEY+['Units_Sold_Forecast'],'Unexpected submission format')
        require(sorted(test.Date.unique())==list(pd.period_range('2026-11','2028-05',freq='M').astype(str)),'Unexpected test months')
        print('Cleaning the supplied files',flush=True)
        history,master,macro=clean(files,out)
        print('Evaluating two 19-month windows and forecasting the supplied test keys',flush=True)
        drivers(history,macro,out)
        settings_file=ROOT/'selected_model.json'
        settings=json.loads(settings_file.read_text(encoding='utf-8')) if settings_file.exists() else None
        result=forecast(history,test,master,macro,files['events_calendar'],out,settings)
        for name in ['inventory_stockouts','events_calendar']:
            files[name].to_csv(out/(name+'.csv'),index=False)
        # Guardrails run before publishing. A failed hard limit raises here, so the build is never published.
        print('Checking guardrails',flush=True)
        from guardrails import evaluate as check_guardrails
        result['guardrails']=check_guardrails(out,settings)
        result.update(archive_sha256=hashlib.sha256(archives[0].read_bytes()).hexdigest(),input_rows={k:len(v) for k,v in files.items()},clean_rows=len(history),scorable_history=int(history.Demand.notna().sum()))
        (out/'manifest.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        dest=builds/('build-'+out.name)
        out.rename(dest)
        publish(dest,builds)
        # Refresh the static dashboard from the build that was just published.
        export_dashboard(ROOT/'outputs')
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
