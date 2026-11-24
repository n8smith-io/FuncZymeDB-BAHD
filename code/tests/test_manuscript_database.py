"""Verify that scientific inputs, rather than saved drawing positions, drive panels."""
import sys
from pathlib import Path

import pytest
from types import SimpleNamespace
import copy
import json

from matplotlib.text import Text

from matplotlib.colors import to_hex

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/viz'))
import manuscript_database as m


def test_species_states_follow_database_records(tmp_path):
    lineage=tmp_path/'lineages.tsv'
    lineage.write_text('BINOMIAL_NAME\tCLADE1\nTest species\tDicots\n')
    genomes=tmp_path/'genomes.txt';genomes.write_text('Test species v1.0\n')
    db={'enzymes':{'a':{'organism':'Test species','fasta_id':'a'},
                   'b':{'organism':'Test species','fasta_id':'a'},
                   'c':{'organism':'Test species','fasta_id':'NA'}}}
    bars,evidence,rows=m.sequence_bars(db,lineage,genomes)
    assert (rows[0].unique,rows[0].redundant,rows[0].no_seq)==(1,1,1)
    assert rows[0].phytozome14
    db['enzymes']['c']['fasta_id']='c'
    _,_,changed=m.sequence_bars(db,lineage,genomes)
    assert (changed[0].unique,changed[0].no_seq)==(2,0)


@pytest.mark.study_inputs
def test_network_counts_are_recomputed_from_reactions():
    db=json.loads(m.MANUSCRIPT_DB.read_text())
    graph=m.reaction_graph(db)
    empty=copy.deepcopy(db);empty['reactions']={}
    assert graph.number_of_edges() == 240
    assert graph.nodes['Steroids']['unique_compounds'] == 19
    assert graph.nodes['Unclassified']['unique_compounds'] == 45
    assert {'Caffeoyl-CoA', 'Feruloyl-CoA', 'p-Coumaroyl-CoA'} <= set(graph)
    assert m.reaction_graph(empty).number_of_edges()==0
    for _,_,edge in graph.edges(data=True):
        assert edge['weight']==len(set(edge['compounds']))


def test_reaction_graph_filters_free_coa_before_counting_edges():
    db = {
        'enzymes': {},
        'compounds': {
            '(CoA)': {'canonical_name': '(CoA)', 'alternative_names': ['reverse carrier'],
                      'is_donor': True, 'aliphatic': True},
            'Acetyl-CoA': {'is_donor': True, 'aliphatic': True, 'alternative_names': ['acetyl alias']},
            'p-coumaroyl D-glucose (CoA)': {'is_donor': True, 'aromatic': True},
            'acyl-CoA': {'is_donor': True},
            'conflicting donor': {'is_donor': True, 'aliphatic': True, 'aromatic': True},
            'alcohol': {'alternative_names': ['alcohol alias']},
        },
        'reactions': {
            'reverse': {'donors': ['(CoA)', 'CoA', 'coenzyme A', 'reverse carrier'],
                        'acceptors': ['acetylated compound']},
            'forward': {'donors': ['acetyl alias'], 'acceptors': ['alcohol', 'alcohol alias']},
            'glucose': {'donors': ['p-coumaroyl D-glucose (CoA)', 'acyl-CoA'], 'acceptors': ['alcohol']},
            'unassigned': {'donors': ['acyl-CoA', 'conflicting donor'], 'acceptors': ['unknown']},
        },
    }
    graph = m.reaction_graph(db)
    assert set(graph) == {'Acetyl-CoA', 'p-coumaroyl D-glucose (CoA)', 'Unclassified'}
    assert graph.nodes['Unclassified']['unique_compounds'] == 1
    assert graph['Acetyl-CoA']['Unclassified']['reactions'] == ['forward']
    assert graph['Acetyl-CoA']['Unclassified']['compounds'] == ['alcohol']
    historical = m.reaction_graph(db, historical=True)
    assert set(historical) - set(graph) == {'acyl-CoA', 'conflicting donor'}
    assert historical.nodes['Unclassified']['unique_compounds'] == 2


@pytest.mark.study_inputs
def test_figure2_uses_current_linkage_and_unconstrained_spring_layout(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path / 'figure2.pdf', heatmap_min_degree=3,
                           colors=ROOT / 'data/viz/color_choices.json')
    graph = m.reaction_graph(json.loads(m.MANUSCRIPT_DB.read_text()))
    matrix, acceptors, donors = m.figure2_heatmap(graph, args.heatmap_min_degree)
    expected_cols, _ = m.network.hierarchical_axis_order(matrix.T, donors)
    expected_rows, _ = m.network.hierarchical_axis_order(matrix, acceptors)
    original_layout = m.nx.spring_layout
    calls = []

    def capture_layout(graph_input, **kwargs):
        assert graph_input is graph
        assert 'pos' not in kwargs and 'fixed' not in kwargs
        calls.append(original_layout(graph_input, **kwargs))
        return calls[-1]

    monkeypatch.setattr(m.nx, 'spring_layout', capture_layout)
    monkeypatch.setattr(m.S, 'caption', lambda *args, **kwargs: '')
    fig = m.plt.figure(figsize=m.S.PAGE)
    try:
        metadata, _ = m.figure2(fig, args, graph)
        assert len(calls) == 1
        nodes = m.pd.read_csv(tmp_path / 'figure2_nodes.tsv', sep='\t').set_index('node')
        for node, position in calls[0].items():
            m.np.testing.assert_allclose(nodes.loc[node, ['x', 'y']].to_numpy(dtype=float), position)
        heatmap = fig.axes[0]
        assert heatmap.get_ylabel() == 'Acceptor category'
        assert [label.get_text() for label in heatmap.get_xticklabels()] == [donors[i] for i in expected_cols]
        assert [label.get_text() for label in heatmap.get_yticklabels()] == [acceptors[i] for i in expected_rows]
        assert all(label.get_color() == 'black' for label in heatmap.get_xticklabels())
        symbols = next(a for a in heatmap.collections if a.get_gid() == 'heatmap-donor-symbols')
        assert len(symbols.get_offsets()) == len(donors)
        markers = [artist for artist in fig.axes[-1].collections if hasattr(artist, 'get_sizes')]
        assert len(markers) == graph.number_of_nodes()
        for (node, info), marker in zip(graph.nodes(data=True), markers):
            expected = 85 if info['type'] == 'donor' else 85 + 8 * (info['unique_compounds'] - 1)
            assert marker.get_sizes().item() == nodes.loc[node, 'marker_area_pt2'] == expected
        assert len({marker.get_linewidths().item() for marker in markers}) == 1
        panel_b = fig.axes[-1]
        labels = {text.get_text(): text for text in panel_b.texts
                  if text.get_gid().startswith('embedded-donor-')}
        assert labels.keys() == set(donors)
        fig.canvas.draw()
        boxes = []
        for donor, label in labels.items():
            m.np.testing.assert_allclose(label.xy, calls[0][donor])
            assert label.arrow_patch is not None
            box = Text.get_window_extent(label)
            assert not any(box.overlaps(other) for other in boxes)
            boxes.append(box)

        ellipses = metadata['highlighted_communities']
        assert [(e['group'], len(e['members'])) for e in ellipses] == [('acetyl', 5), ('phenolic', 13)]
        for ellipse, enclosed_edges in zip(ellipses, (4, 39)):
            params = (*ellipse['center'], *(d / 2 for d in ellipse['diameters']),
                      m.np.deg2rad(ellipse['angle']))
            centers = nodes[['x', 'y']].to_numpy()
            inside = m.np.linalg.norm(m.ellipse_coordinates(centers, params), axis=1) < 1
            assert set(nodes.index[inside]) == set(ellipse['members'])
            assert graph.subgraph(ellipse['members']).number_of_edges() == enclosed_edges
    finally:
        m.plt.close(fig)


def test_entry_points_use_numerical_builder():
    for n in (1,2,4):
        source=(ROOT/f'code/viz/plot_main_figure{n}.py').read_text()
        assert 'from manuscript_database import main' in source
        assert 'manuscript_reference' not in source
    source=(ROOT/'code/viz/manuscript_database.py').read_text()
    assert 'figure1_table' not in source
    assert '_reference.json' not in source


@pytest.mark.study_inputs
def test_figure1_draws_group_dividers_and_annotations(tmp_path, monkeypatch):
    args = SimpleNamespace(
        output=tmp_path / 'figure1.pdf',
        lineages=ROOT / 'data/orthology/BAHDv8_species_lineages.tsv',
        genomes=ROOT / 'data/reference/phytozome_14_genomes.txt',
        schema=ROOT / 'data/reference/npclassifier_schema.json',
        colors=ROOT / 'data/viz/color_choices.json',
    )
    db = json.loads(m.MANUSCRIPT_DB.read_text())
    monkeypatch.setattr(m.S, 'caption', lambda fig, number, title, body, **kwargs: body)
    fig = m.plt.figure(figsize=m.S.PAGE)
    try:
        metadata, caption = m.figure1(fig, args, db)
        lower, upper, compounds = fig.axes
        assert list(upper.get_yticks()) == [160, 170]
        assert list(lower.get_yticks()) == [0, 10, 20, 30, 40]
        lower_spacing = lower.transData.transform((0, 10))[1] - lower.transData.transform((0, 0))[1]
        upper_spacing = upper.transData.transform((0, 170))[1] - upper.transData.transform((0, 160))[1]
        m.np.testing.assert_allclose(upper_spacing, lower_spacing)
        assert 'The acceptor counts include' not in caption
        assert metadata['n_enzyme_entries'] == 430
        assert metadata['n_species'] == 159
        assert metadata['n_plotted_enzyme_entries'] == 417
        assert metadata['n_omitted_single_entry_phytozome_species'] == 13
        assert metadata['acceptor_counts']['Steroids'] == 15
        assert metadata['acceptor_counts']['Unclassified'] == 21
        bars = m.pd.read_csv(tmp_path / 'figure1_bars.tsv', sep='\t')
        aromatic = bars[(bars['panel'] == 'B') & (bars['category'] == 'aromatic')]
        assert aromatic.set_index('bucket')['count'].to_dict() == {'seq_assoc': 36, 'no_seq_assoc': 3}
        positions = {label.get_text(): label.get_position()[0] for label in compounds.get_xticklabels()}
        for label, expected_color in (('Carbohydrates (p)', m.P.NEUTRAL_GREY),
                                      ('Unclassified', m.P.UNCLASSIFIED_GREY)):
            bar = next(bar for bar in compounds.patches if bar.get_y() == 0 and
                       m.np.isclose(bar.get_x() + bar.get_width() / 2, positions[label]))
            assert to_hex(bar.get_facecolor()) == expected_color.lower()
        assert 'Dicot Unique Sequence' in {text.get_text() for text in upper.get_legend().get_texts()}
        for ax, gid in ((lower, 'phytozome-divider-lower'), (upper, 'phytozome-divider-upper'),
                        (compounds, 'donor-acceptor-divider')):
            divider = next(line for line in ax.lines if line.get_gid() == gid)
            assert divider.get_linestyle() == '--'
            left, right = divider.get_xdata()
            assert left == right
            centers = [bar.get_x() + bar.get_width() / 2 for bar in ax.patches]
            assert min(centers) < left < max(centers)
        assert {'Non-Phytozome', 'Phytozome 14 Species (>1 entry)'} <= {
            text.get_text() for text in upper.texts
        }
        assert 'Denotes unique classes within a superclass' in {
            text.get_text() for text in compounds.get_legend().get_texts()
        }
    finally:
        m.plt.close(fig)
