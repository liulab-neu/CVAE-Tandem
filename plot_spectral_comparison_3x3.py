#!/usr/bin/env python3
"""Create publication-style 3x3 spectral comparison figures."""

import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/tandem-mpl-cache')

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from scipy.signal import find_peaks, peak_prominences


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BLUE = '#0072B2'
ORANGE = '#D55E00'
DARK = '#202020'
FIGSIZE = (11.0, 8.8)
FIG_DPI = 600


matplotlib.rcParams.update({
    'font.family': 'serif',
    # Times New Roman is not installed here; Nimbus Roman is the Times-metric
    # clone that is, so it has to precede the DejaVu fallback or the figure
    # silently renders in a visibly different face from its neighbours.
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif', 'serif'],
    # Only the panel letters are sans-serif, in Arial like the letters of the
    # paper's other figures.  Liberation Sans has Arial's metrics and stands
    # in where Arial is not installed; the SVG names Arial first, so Word and
    # PowerPoint show Arial.
    'font.sans-serif': ['Arial', 'Liberation Sans', 'Nimbus Sans',
                        'DejaVu Sans'],
    'font.size': 16.0,
    'axes.labelsize': 17.0,
    'axes.titlesize': 17.0,
    'axes.linewidth': 0.8,
    'xtick.labelsize': 16.0,
    'ytick.labelsize': 16.0,
    'legend.fontsize': 16.0,
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    # Keep labels as real SVG text so PowerPoint and browser renderers retain
    # word spacing and the figure remains editable.
    'svg.fonttype': 'none',
})


# Notch-position labels.  Each notch gets a two-line stack set right against
# it: the reference dip on top and the response dip below, each printed in its
# own curve's colour.  The colour says which curve a value belongs to and the
# placement says which notch, so no leader lines are drawn.  The gray labels on
# long leaders that these replace left both open: a notch's two values looked
# alike, and the leaders crossed each other and the curves.
NOTCH_LABEL_SIZE = 14.0
# Baseline-to-baseline distance of the two lines, in font sizes.
NOTCH_LABEL_LEADING = 1.15
# Space kept between a stack and the curves' centre lines, the frame and other
# stacks.  At 3 pt the 450 nm stack of the 450/550 Direct Tandem panel no
# longer fits between its two notches; 2.5 pt still leaves white space past
# the curves' own line width.
NOTCH_LABEL_CLEARANCE_PT = 2.5
# A stack further than this from its notch no longer reads as that notch's.
NOTCH_LABEL_REACH_NM = 40.0
# Baselines tried for the lower line, lowest first, in transmittance.
NOTCH_LABEL_BASELINES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
# Height of a digit above its baseline, in font sizes (Times and Nimbus Roman).
DIGIT_HEIGHT = 0.68


def load_columns(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Required plotting data not found: {path}')
    with open(path, 'r', encoding='utf-8') as data_file:
        names = data_file.readline().strip().split('\t')
    values = np.loadtxt(path, delimiter='\t', skiprows=1, ndmin=2)
    if values.shape[1] != len(names):
        raise ValueError(
            f'Header/data column mismatch in {path}: '
            f'{len(names)} names, {values.shape[1]} columns.'
        )
    return {name: values[:, index] for index, name in enumerate(names)}


def ideal_reference_for_grid(base_dir, wavelengths):
    """Load the canonical ideal target on the case's actual CST grid."""
    columns = load_columns(os.path.join(
        base_dir, 'cvae', 'cvae_data.txt'
    ))
    reference_wavelengths = columns['wavelength_nm']
    wavelengths = np.asarray(wavelengths, dtype=float)
    if wavelengths.shape != reference_wavelengths.shape or not np.allclose(
        wavelengths,
        reference_wavelengths,
        rtol=0.0,
        atol=5.0e-4,
    ):
        raise ValueError(
            f'Ideal-target wavelength grid does not match the response grid '
            f'in {base_dir}.'
        )
    return columns['ideal_target_transmittance']


def panel_data(peak_kind, case, method):
    base_dir = os.path.join(ROOT_DIR, peak_kind, case)
    if peak_kind == '1peak':
        if method == 'tandem':
            columns = load_columns(os.path.join(
                base_dir, 'tandem', 'tandem_pred_0_data.txt'
            ))
            wavelengths = columns['wavelength_nm']
            return (
                wavelengths,
                ideal_reference_for_grid(base_dir, wavelengths),
                columns['predicted_transmittance'],
            )
        if method == 'cvae':
            columns = load_columns(os.path.join(
                base_dir, 'cvae', 'cvae_data.txt'
            ))
            return (
                columns['wavelength_nm'],
                columns['cvae_target_transmittance'],
                columns['tandem_response_transmittance'],
            )
        columns = load_columns(os.path.join(
            base_dir, 'cst', 'cst_data.txt'
        ))
        return (
            columns['wavelength_nm'],
            columns['final_result_transmittance'],
            columns['cst_average_transmittance'],
        )

    if method == 'tandem':
        columns = load_columns(os.path.join(
            base_dir, 'tandem', 'tandem_data.txt'
        ))
        wavelengths = columns['wavelength_nm']
        return (
            wavelengths,
            ideal_reference_for_grid(base_dir, wavelengths),
            columns['tandem_response_transmittance'],
        )
    if method == 'cvae':
        columns = load_columns(os.path.join(
            base_dir, 'cvae', 'cvae_data.txt'
        ))
        return (
            columns['wavelength_nm'],
            columns['cvae_target_transmittance'],
            columns['tandem_response_transmittance'],
        )
    columns = load_columns(os.path.join(
        base_dir, 'cst', 'cst_data.txt'
    ))
    # The double-notch column used to be the nearest dataset sample, which was
    # a stand-in while CST could not be launched. It is now the mean of the
    # 0/30/60 degree runs of the selected design, matching both the single-notch
    # column and the angle average the networks are trained on.
    return (
        columns['wavelength_nm'],
        columns['final_network_transmittance'],
        columns['cst_average_transmittance'],
    )


def resonance_indices(wavelengths, response, count):
    wavelengths = np.asarray(wavelengths, dtype=float)
    response = np.asarray(response, dtype=float)
    if count == 1:
        return np.array([int(np.argmin(response))], dtype=int)

    spacing = float(np.median(np.diff(wavelengths)))
    minimum_distance = max(1, int(round(20.0 / spacing)))
    candidates, _ = find_peaks(
        -response,
        prominence=0.01,
        distance=minimum_distance,
    )
    if len(candidates) < count:
        candidates, _ = find_peaks(-response, distance=minimum_distance)
    if len(candidates) < count:
        return np.argsort(response)[:count]
    prominences = peak_prominences(-response, candidates)[0]
    selected = candidates[np.argsort(prominences)[-count:]]
    return np.sort(selected)


def curve_spans(wavelengths, curves, low, high):
    """Wavelength intervals over which any of the curves enters [low, high]."""
    blocked = np.zeros(len(wavelengths) - 1, dtype=bool)
    for curve in curves:
        # A segment enters the band if its two ends straddle or touch it, so a
        # steep wall that jumps across the band between samples still counts.
        blocked |= (
            (np.minimum(curve[:-1], curve[1:]) <= high)
            & (np.maximum(curve[:-1], curve[1:]) >= low)
        )
    edges = np.flatnonzero(np.diff(np.concatenate(([0], blocked, [0]))))
    return [
        (wavelengths[begin], wavelengths[end])
        for begin, end in zip(edges[::2], edges[1::2])
    ]


def nearest_clear_anchor(rows, start, pad, x_min, x_max, side):
    """Closest shared anchor beside ``start`` at which every row is clear.

    Each row is ``(width, spans)``: its text width and the intervals blocked
    at its own height.  On the right the anchor is the rows' common left edge,
    on the left their common right edge, matching the text alignment used for
    that side.  Checking the rows separately rather than one box around both
    matters between two notches, where the open space narrows with height.
    """
    def is_clear(anchor):
        for width, spans in rows:
            left, right = ((anchor - pad, anchor + width + pad)
                           if side == 'right'
                           else (anchor - width - pad, anchor + pad))
            if left < x_min or right > x_max:
                return False
            if any(begin < right and end > left for begin, end in spans):
                return False
        return True

    if side == 'right':
        candidates = sorted({start} | {
            end + pad for _, spans in rows for _, end in spans
            if end + pad > start
        })
    else:
        candidates = sorted({start} | {
            begin - pad for _, spans in rows for begin, _ in spans
            if begin - pad < start
        }, reverse=True)
    for anchor in candidates:
        if is_clear(anchor):
            return anchor
    return None


def label_notches(
    ax,
    renderer,
    wavelengths,
    reference,
    response,
    count,
    reference_values=None,
):
    """Mark each dip and print its position beside its notch.

    ``reference_values`` replaces the measured reference positions: the ideal
    target is drawn on the CST grid, so its dip lands on the nearest sample
    (610.2 nm) rather than on the requested design wavelength (610 nm).
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    curves = (np.asarray(reference, dtype=float),
              np.asarray(response, dtype=float))
    dips = [resonance_indices(wavelengths, curve, count) for curve in curves]
    for indices, curve, color in zip(dips, curves, (ORANGE, BLUE)):
        ax.scatter(
            wavelengths[indices],
            curve[indices],
            s=16,
            color=color,
            edgecolors='white',
            linewidths=0.55,
            zorder=5,
        )

    # Points to data units, from the axes' size on the canvas.
    frame = ax.get_window_extent(renderer)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    pixels_per_point = ax.figure.dpi / 72.0
    nm_per_point = (x_max - x_min) / frame.width * pixels_per_point
    t_per_point = (y_max - y_min) / frame.height * pixels_per_point
    pad_x = NOTCH_LABEL_CLEARANCE_PT * nm_per_point
    pad_y = NOTCH_LABEL_CLEARANCE_PT * t_per_point
    line_step = NOTCH_LABEL_LEADING * NOTCH_LABEL_SIZE * t_per_point
    digit_height = DIGIT_HEIGHT * NOTCH_LABEL_SIZE * t_per_point

    occupied = []
    for notch in range(count):
        reference_x = float(wavelengths[dips[0][notch]])
        response_x = float(wavelengths[dips[1][notch]])
        reference_text = (
            f'{reference_x:.1f}'
            if reference_values is None
            else f'{float(reference_values[notch]):g}'
        )
        texts = [
            ax.text(
                0.0,
                0.0,
                label,
                color=color,
                fontsize=NOTCH_LABEL_SIZE,
                va='baseline',
                zorder=6,
            )
            for label, color in (
                (reference_text, ORANGE),
                (f'{response_x:.1f}', BLUE),
            )
        ]
        widths = [
            text.get_window_extent(renderer).width
            / pixels_per_point * nm_per_point
            for text in texts
        ]

        # A lone notch, and the longer-wavelength one of a pair, is labelled
        # on its right and the shorter one of a pair on its left, so the two
        # stacks take the outer sides, where the spectrum is open.  A notch
        # with no room there (450 nm, against the frame) takes the other side.
        sides = ('left', 'right') if notch < count - 1 else ('right', 'left')
        placement = None
        for side in sides:
            start = (max(reference_x, response_x) if side == 'right'
                     else min(reference_x, response_x))
            for baseline in NOTCH_LABEL_BASELINES:
                rows = []
                for width, row_baseline in zip(
                    widths, (baseline + line_step, baseline)
                ):
                    low = row_baseline - pad_y
                    high = row_baseline + digit_height + pad_y
                    spans = curve_spans(wavelengths, curves, low, high)
                    spans += [
                        (left, right)
                        for left, right, bottom, top in occupied
                        if bottom < high and top > low
                    ]
                    rows.append((width, spans))
                anchor = nearest_clear_anchor(
                    rows, start, pad_x, x_min, x_max, side
                )
                if (anchor is not None
                        and abs(anchor - start) <= NOTCH_LABEL_REACH_NM):
                    placement = side, anchor, baseline
                    break
            if placement is not None:
                break
        if placement is None:
            raise ValueError(
                f'No room beside the notch at {response_x:.1f} nm for its '
                f'labels.'
            )

        side, anchor, baseline = placement
        alignment = 'left' if side == 'right' else 'right'
        for text, width, row_baseline in zip(
            texts, widths, (baseline + line_step, baseline)
        ):
            text.set_position((anchor, row_baseline))
            text.set_horizontalalignment(alignment)
            left = anchor if side == 'right' else anchor - width
            occupied.append((
                left - pad_x,
                left + width + pad_x,
                row_baseline - pad_y,
                row_baseline + digit_height + pad_y,
            ))


def style_axis(ax):
    ax.set_xlim(380, 800)
    ax.set_ylim(-0.025, 1.025)
    ax.xaxis.set_major_locator(FixedLocator([400, 500, 600, 700, 800]))
    ax.yaxis.set_major_locator(
        FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2g'))
    ax.tick_params(
        axis='both',
        which='major',
        direction='in',
        top=True,
        right=True,
        length=3.0,
        width=0.65,
        pad=2.0,
    )
    ax.tick_params(
        axis='both',
        which='minor',
        direction='in',
        top=True,
        right=True,
        length=1.7,
        width=0.5,
    )
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_color('#4B4B4B')
        spine.set_linewidth(0.8)
    ax.tick_params(labelbottom=True, labelleft=True)


def create_figure(peak_kind):
    if peak_kind == '1peak':
        # 410/530/610 rather than 470/550/630: only these three carry the CST
        # simulation the third column needs.
        cases = ('410', '530', '610')
        row_labels = ('410 nm', '530 nm', '610 nm')
        output_stem = 'single_peak_spectral_comparison_3x3'
        resonance_count = 1
    else:
        # Picked from the 30-pair sweep for a direct-route miss the CVAE route
        # closes, at round target wavelengths, and restricted to the pairs that
        # carry the full-wave run the third column needs.
        cases = ('500_550', '450_550', '500_650')
        row_labels = ('500 / 550 nm', '450 / 550 nm', '500 / 650 nm')
        output_stem = 'dual_peak_spectral_comparison_3x3'
        resonance_count = 2

    methods = ('tandem', 'cvae', 'cst')
    column_titles = (
        'Direct Tandem',
        'CVAE-Assisted Tandem',
        'CST Validation',
    )
    reference_labels = ('Ideal Target Spectrum', 'CVAE Generated Spectrum',
                        'CST Simulated Spectrum')

    fig, axes = plt.subplots(
        3,
        3,
        figsize=FIGSIZE,
        sharex=True,
        sharey=True,
    )
    # Set before anything is drawn: the notch labels are fitted against the
    # axes' final size on the canvas.
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.075,
        # Leaves the two-line 16 pt legend as much room above the panels as
        # the titles leave above the legend.
        top=0.867,
        wspace=0.24,
        hspace=0.22,
    )
    renderer = fig.canvas.get_renderer()
    for row, (case, row_label) in enumerate(zip(cases, row_labels)):
        requested_resonances = tuple(
            float(value) for value in case.split('_')
        )
        for column, method in enumerate(methods):
            ax = axes[row, column]
            wavelengths, reference, response = panel_data(
                peak_kind, case, method
            )
            if method == 'cst':
                first_curve = reference
                second_curve = response
            else:
                first_curve = response
                second_curve = reference

            ax.plot(
                wavelengths,
                first_curve,
                color=BLUE,
                linewidth=1.35,
                solid_capstyle='round',
                label='Model response',
                zorder=3,
            )
            ax.plot(
                wavelengths,
                second_curve,
                color=ORANGE,
                linewidth=1.15,
                linestyle=(0, (4, 2.2)),
                dash_capstyle='round',
                label=reference_labels[column],
                zorder=2,
            )
            style_axis(ax)
            # Every column carries the two-line stack: the orange curve's dip
            # on top and the blue curve's below. In the CST column that is the
            # simulated dip over the network's, so the validation gap can be
            # read off the panel itself.
            label_notches(
                ax,
                renderer,
                wavelengths,
                second_curve,
                first_curve,
                resonance_count,
                # The Direct-Tandem reference is the analytic ideal target, so
                # it carries the requested design wavelengths.  The CVAE
                # reference is a generated, physically realisable spectrum and
                # the CST reference a simulated one, so both carry their own
                # measured resonance positions.
                reference_values=(
                    requested_resonances if method == 'tandem' else None
                ),
            )

    # Axis labels go on every panel of the left column and bottom row rather
    # than once for the whole grid.
    for ax in axes[:, 0]:
        ax.set_ylabel('Transmittance', fontsize=16.0, color=DARK)
    for ax in axes[-1, :]:
        ax.set_xlabel('Wavelength (nm)', fontsize=16.0, color=DARK)
    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[-1, :])

    # Every word capitalised, like the column titles and the method names in
    # them; mixing the two styles within one legend read as inconsistent.
    column_legend_labels = (
        ('Ideal Target Spectrum', 'Direct Tandem Response'),
        ('CVAE Generated Spectrum', 'CVAE-Assisted Response'),
        ('CST Simulated Spectrum', 'Final Network Response'),
    )
    orange_handle = Line2D(
        [], [], color=ORANGE, linewidth=1.15, linestyle=(0, (4, 2.2))
    )
    blue_handle = Line2D([], [], color=BLUE, linewidth=1.35)
    # Panel letters sit at the left edge of each column's labels, on the
    # column titles' line: same size, same top, so they read as one row.
    # At 16 pt the letters take the same share of the figure width as those
    # of the paper's other figures.
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    title_top = 0.975
    for column, labels in enumerate(column_legend_labels):
        position = axes[0, column].get_position()
        center_x = 0.5 * (position.x0 + position.x1)
        fig.text(
            center_x,
            title_top,
            column_titles[column],
            ha='center',
            va='top',
            fontsize=16.0,
            fontweight='bold',
            color=DARK,
        )
        column_left = min(
            ax.get_tightbbox(renderer).x0 for ax in axes[:, column]
        )
        fig.text(
            to_figure.transform((column_left, 0.0))[0],
            title_top,
            f'({"abc"[column]})',
            ha='left',
            va='top',
            fontsize=16.0,
            fontfamily='sans-serif',
            color=DARK,
        )
        fig.legend(
            (orange_handle, blue_handle),
            labels,
            loc='upper center',
            bbox_to_anchor=(center_x, 0.945),
            ncol=1,
            frameon=False,
            # The legend is centred on its column, so its width has to stay
            # inside the column: the spelled-out labels are wide enough that a
            # full-length handle at the body size pushes the entry out past the
            # panel's left edge.  1.3 x 16 pt keeps the handle at the 21 pt it
            # had at the earlier 14 pt legend size.
            handlelength=1.3,
            handletextpad=0.35,
            labelspacing=0.20,
            borderaxespad=0,
            # The same size as the titles and axis labels.
            fontsize=16.0,
        )

    output_dir = os.path.join(ROOT_DIR, peak_kind, 'figures')
    os.makedirs(output_dir, exist_ok=True)
    tiff_path = os.path.join(output_dir, output_stem + '.tiff')
    pdf_path = os.path.join(output_dir, output_stem + '.pdf')
    svg_path = os.path.join(output_dir, output_stem + '.svg')
    fig.savefig(
        tiff_path,
        dpi=FIG_DPI,
        bbox_inches='tight',
        pad_inches=0.04,
        facecolor='white',
        pil_kwargs={'compression': 'tiff_lzw'},
    )
    fig.savefig(
        pdf_path,
        bbox_inches='tight',
        pad_inches=0.04,
        facecolor='white',
    )
    fig.savefig(
        svg_path,
        bbox_inches='tight',
        pad_inches=0.04,
        facecolor='white',
    )
    # The PNG was missing from this list, so the copy on disk kept whatever
    # labels it was last exported with while the other three formats moved on.
    fig.savefig(
        os.path.join(output_dir, output_stem + '.png'),
        dpi=FIG_DPI,
        bbox_inches='tight',
        pad_inches=0.04,
        facecolor='white',
    )
    plt.close(fig)
    return (tiff_path, pdf_path, svg_path,
            os.path.join(output_dir, output_stem + '.png'))


def main():
    for peak_kind in ('1peak', '2peak'):
        for path in create_figure(peak_kind):
            print(f'Saved: {path}')


if __name__ == '__main__':
    main()
