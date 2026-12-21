"""Optional Jupyter presentation helpers. All inputs are explicit."""
from collections import Counter
from html import escape
import math
import re
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

from .trees import tree_svg, popular_pairs
from .metrics import group_key, original_formula, parts, summarize
from .selection import select_components
from .training import progress


def show_history(run):
    """Display actual metrics from a saved training trajectory."""
    history = run["history"]
    print("Сохранённое обучение · шагов", len(history), "· генераций", run["total"])
    for h in history:
        if h["step"] in (1, len(history)) or h["step"] % run["config"]["log_every"] == 0:
            print(progress(h, len(history)))


def number(value, digits=5):
    if value is None:
        return '—'
    s = f'{value:.{digits}g}'
    if 'e' not in s:
        return s
    a,b = s.split('e')
    return f'{a}·10<sup>{int(b)}</sup>'


def equation(row,task):
    if row is None:
        return 'Нет оценки на train или validation'
    scales = dict(zip(task['variables'],task['xscale']))
    text = original_formula(row,scales,task['yscale'])
    text = re.sub(r'(\d)e([+-]?\d+)',lambda m:f'{m[1]}·10<sup>{int(m[2])}</sup>',escape(text))
    return text.replace(' + ',' <wbr>+ ').replace(' − ',' <wbr>− ')


def table(head,body):
    def tr(cells,header=False):
        tag = 'th' if header else 'td'
        color = 'background:#173651;color:#fff;' if header else 'border-bottom:1px solid #d5e0e5;'
        return '<tr>'+''.join(f'<{tag} style="{color}padding:8px 10px;text-align:left;vertical-align:top">{x}</{tag}>' for x in cells)+'</tr>'
    return ('<div style="overflow:auto;margin:8px 0 16px"><table style="width:100%;font-size:13px;line-height:1.55;'
            'border-collapse:collapse;background:#fff;color:#14304a"><thead>'+tr(head,True)+'</thead><tbody>'
            +''.join(tr(row) for row in body)+'</tbody></table></div>')


def overview(tasks, runs):
    body=[]
    leaders=[]
    for n,run in sorted(runs.items()):
        s = summarize(tasks[n],run)
        top=run['rows'][0]
        hit_text = (f"{s['match0']} → <b>{s['match1']}</b>" if s["match1"] is not None else "—")
        body.append([f"{n}. {escape(tasks[n]['title'])}",f"{top['n']} × {top['ties']}",
                     f"{number(s['before'],3)} → {number(s['after'],3)}",s['shortened'],
                     hit_text,number(s['mse0']),number(s['mse1']),s['paired']])
        if s['groups']:
            key,count=s['groups'].most_common(1)[0]
            row=s['example'][key]['after']
            ties=sum(v==count for v in s['groups'].values())
            note=f'<br>Лидеров {ties}' if ties>1 else ''
            leaders.append([f"{n}. {escape(tasks[n]['title'])}",f"<b>{count}/{run['total']}</b>{note}",
                            equation(row,tasks[n]),number(row['test_mse'])])
    display(HTML(table(['Задача','Частота × лидеров','Слагаемых в среднем','Короче','Эталон до → после',
                        'Медиана test до','Медиана test после','Пар'],body)))
    display(HTML('<h4>Самые частые наборы слагаемых после отбора</h4>'
                 '<p>Частота относится ко всей группе. Коэффициенты и test MSE приведены для одного её представителя.</p>'
                 +table(['Задача','Частота','Пример формулы','Test MSE примера'],leaders)))


def curves24(run):
    history=run['history']
    if not history:
        return
    fig,axes=plt.subplots(1,3,figsize=(11,2.1),layout='constrained')
    for ax,key,label,color in zip(axes,('tb','log_z','nodes'),('Ошибка TB','log Z','Узлы с коэффициентами'),
                                  ('#6a56a8','#176f88','#008271')):
        vals=np.asarray([h[key] for h in history])
        x=np.arange(len(vals))+1
        if key=='tb':
            ax.set_yscale('log')
            vals=np.maximum(vals,1e-14)
        ax.plot(x,vals,color=color,alpha=.2,lw=.6)
        k=min(len(vals),50)
        ax.plot(x[k-1:],np.convolve(vals,np.full(k,1/k),'valid'),color=color,lw=1.6)
        ax.set_title(label,loc='left',size=11,pad=7)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel('Шаг Adam',fontsize=8)
    plt.show()
    plt.close(fig)


def formula_cell(row,task):
    if row is None:
        return '<span style="color:#835325">Нет оценки train или validation</span>'
    return (f'<div style="min-width:220px;overflow-wrap:anywhere;font-size:15px">{equation(row,task)}</div>'
            f'<div style="margin-top:5px;color:#536879">Слагаемых {len(parts(row))} · val {number(row["validation_mse"])}'
            f' · <b style="color:#00675e">test {number(row["test_mse"])}</b></div>')


def compare_rows(task,run,rows):
    body=[]
    for r in rows:
        a=r['after']
        left=(f"<b>№ {r['index']}</b><br>{r['n']} из {run['total']}<br>"
              f"<small>Ранг {r['rank']}<br>P = {number(math.exp(r['logp']),3)}</small>")
        body.append([left,formula_cell(r,task),formula_cell(a,task)])
    display(HTML(table(['Дерево','До отбора · MSE','После отбора · MSE'],body)))


def _tree_panel(task, row, label, frequency, removed=()):
    if row is None:
        return ('<div style="flex:1 1 320px;background:#fff;box-sizing:border-box;padding:12px">'
                '<strong>После отбора</strong><p>Отбор пропущен. Нет оценки train или validation.</p></div>')
    graph = tree_svg(row, expanded=False, removed=removed)
    return (
        '<div style="flex:1 1 320px;min-width:0;background:#fff;padding:12px;box-sizing:border-box">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:6px">'
        f'<strong style="font-size:15px">{label}</strong><span style="font-size:13px">{frequency}</span></div>'
        f'<div style="display:flex;overflow-x:auto;min-height:110px;padding:8px 0">{graph}</div>'
        f'<div style="line-height:1.55">{formula_cell(row, task)}</div></div>'
    )


def tree_gallery(task, run, show=5, show_after=3, expand_all=False):
    """Build paired, self-contained SVGs from the actual selection paths."""
    total = run["total"]
    cards = []
    for row, count, position in popular_pairs(task, run, show, show_after):
        after = row["after"]
        removed = [i for i, accepted, _, _ in after["path"] if accepted] if after else []
        ids = ", ".join(str(i + 1) for i in removed)
        change = f"Удалены по порядку · {ids}" if ids else "Без удаления"
        if after is None:
            change = "Отбор пропущен"
        elif len(removed) == 1:
            change = f"Удалено слагаемое № {ids}"
        source = f"Дерево № {row['index']} · {row['n']}/{total}"
        group = f"Группа {count}/{total}" if count is not None else "Нет оценки"
        badge = f" · № {position} после отбора" if position else ""
        short = f"{len(parts(row))} → {len(parts(after))}" if after else "—"
        opened = " open" if expand_all or not cards or position == 1 else ""
        cards.append(
            f'<details{opened} style="margin:8px 0;border:1px solid #c8d8e3;border-radius:8px;'
            'background:#f0f5f9;color:#183852;font-size:13px">'
            '<summary style="cursor:pointer;padding:10px 12px;line-height:1.55">'
            f'<b>{source}</b> &nbsp; → &nbsp; {group}{badge} &nbsp; · &nbsp; Слагаемых {short}</summary>'
            '<div style="display:flex;flex-wrap:wrap;gap:1px;background:#d6e2eb">'
            + _tree_panel(task, row, "До отбора", f"Дерево · {row['n']}/{total}", removed)
            + _tree_panel(task, after, "После отбора", group)
            + f'</div><div style="padding:7px 12px;font-size:12px">{change}</div></details>'
        )
    return (
        '<div style="margin:12px 0"><h4>Деревья формул до и после отбора</h4>'
        '<p style="font-size:13px">Пунктиром отмечены удалённые слагаемые. '
        'Слева указана частота дерева, справа — частота всей группы после отбора. '
        'Нажмите на заголовок пары, чтобы развернуть или свернуть её.</p>'
        + "".join(cards) + "</div>"
    )


def show_trees(task, run, show=5, show_after=3, expand_all=False):
    """Display before/after pairs for both empirical rankings in Jupyter."""
    display(HTML(tree_gallery(task, run, show, show_after, expand_all)))


def task_result(task, run, show=5, show_after=3):
    stats = summarize(task,run)
    rows = run['rows']
    top = rows[0]
    qty = run['total']
    info = (f"Все деревья в выборке различны ({qty} из {qty}). Ниже — примеры с наибольшей P, у всех ранг 1."
            if top['n']==1 else
            f"Разных деревьев — {len(rows)}. Максимальная частота — {top['n']} из {qty}. "
            f"Число структур на первом месте — {top['ties']}.")
    display(HTML(f"<p><b>{escape(task['title'])}</b> · Эталон <b>{escape(task['truth'])}</b></p>"
                 f"<p>{info}</p>"))
    curves24(run)
    limit = max(show,top['ties'] if top['n']>1 else 0)
    compare_rows(task,run,rows[:limit])
    # Distinguish exact action sequences from equivalent external sums.
    raw_groups=Counter()
    for r in rows:
        raw_groups[group_key(r)]+=r['n']
    if len(raw_groups)<len(rows):
        key,count=raw_groups.most_common(1)[0]
        members=[r for r in rows if group_key(r)==key]
        display(HTML(f'<h4>Если не учитывать порядок слагаемых до отбора</h4>'
                     f'<p>Самый частый набор встретился {count} раз из {qty}. '
                     f'Разных исходных деревьев в группе — {len(members)}. '
                     'Ниже приведён один представитель и результат его отбора.</p>'))
        compare_rows(task,run,members[:1])
    goal=stats['groups'].most_common(show_after)
    body=[]
    for key,count in goal:
        r=stats['example'][key]
        members=[z for z in rows if z['after'] and group_key(z['after'])==key]
        tests=[z['after']['test_mse'] for z in members if z['after']['test_mse'] is not None for _ in range(z['n'])]
        body.append([f"<b>{count}/{qty}</b>",f"№ {r['index']}",equation(r['after'],task),
                     number(median(tests) if tests else None)])
    display(HTML('<h4>Какие суммы остались после отбора</h4>'+table(
        ['Частота','Исходное дерево','Формула одного представителя','Медиана test MSE группы'],body)+
        f"<p>Укорочено <b>{stats['shortened']}</b> · совпало с эталоном <b>{stats['match1'] if stats['match1'] is not None else '—'}</b> · "
        f"пропущено {qty-stats['count']} · неудачных проб удаления {stats['failed']}.</p>"
        f"<p>Медиана test MSE для {stats['paired']} сопоставимых пар — {number(stats['mse0'])} → {number(stats['mse1'])}.</p>"))


def inspect_pair(task, run, index, expanded=False, selector=select_components):
    if not 1<=index<=len(run['rows']):
        raise ValueError(f"Допустимые номера от 1 до {len(run['rows'])}")
    r=run['rows'][index-1]
    compare_rows(task,run,[r])
    if not r['after']:
        return
    out=selector(r,task,run['tolerance'],details=True)
    if out['skeleton']!=r['after']['skeleton']:
        print('Повторная подгонка дала другой путь. Ниже показан пересчитанный вариант.')
    cards=[]
    removed = [i for i, accepted, _, _ in out['path'] if accepted]
    for label,row,marked in [('До отбора',r,removed),('После отбора',out,())]:
        cards.append(f'<div style="flex:1;min-width:240px;overflow:auto;background:white;color:#19354b;padding:12px">'
                     f'<b>{label}</b><br>{tree_svg(row,expanded,marked)}<br><code>{escape(row["skeleton"])}</code></div>')
    display(HTML('<div style="display:flex;flex-wrap:wrap;gap:12px">'+''.join(cards)+'</div>'))
    if not out['steps']:
        print('У формулы одно слагаемое. Удалять нечего.')
        return
    threshold = r['validation_mse']*(1+run['tolerance'])
    display(HTML(f'<p>Фиксированный предел validation MSE — <b>{number(threshold,8)}</b>.</p>'))
    body=[]
    for i,step in enumerate(out['steps'],1):
        for trial in step['trials']:
            j=trial['removed']
            chosen=step['best_removal']==j
            action=('Удалено' if step['accepted'] else 'Остановка') if chosen else '—'
            body.append([i, f"{j+1} · {escape(' '.join(parts(r)[j]))}",number(trial['train_mse'],7),
                         number(trial['validation_mse'],7),f'<b>{action}</b>' if chosen else action])
        for failure in step.get('failures',[]):
            j=failure['removed']
            body.append([i, f"{j+1} · {escape(' '.join(parts(r)[j]))}",'—','—',escape(failure['reason'])])
    display(HTML(table(['Шаг','Пробуем убрать №','Train MSE','Validation MSE','Решение'],body)))
