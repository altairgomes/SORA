import os
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import astropy.constants as const
import astropy.units as u
import numpy as np
from astropy.coordinates import GCRS, ITRS, SkyOffsetFrame, SkyCoord, EarthLocation, Angle, get_sun
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning

from sora.config import get_config, input_tests

__all__ = ['OccMap', 'plot_occ_map']


_MAP_OPTIONS = {
    'alpha', 'arrow', 'atcolor', 'atm', 'centermap_delta', 'centermap_geo',
    'centerproj', 'chcolor', 'chord_delta', 'chord_geo', 'countries', 'cpoints',
    'cscale', 'dpi', 'ercolor', 'error', 'fmt', 'hcolor', 'heights', 'labels',
    'lncolor', 'mapsize', 'mapstyle', 'meridians', 'nameimg', 'nscale', 'offset',
    'outcolor', 'parallels', 'path', 'pscale', 'ptcolor', 'resolution', 'ring',
    'rncolor', 'site_name', 'sites', 'sscale', 'states', 'zoom', 'site_box_alpha',
    'band', 'step', 'features', 'label', 'at', 'show_path', 'limb', 'limbs', 'shadow_kwargs',
}


def _copy_map_options(options):
    """Copy display data while retaining callable providers and their models."""
    return {key: value if key == 'limb' and callable(value) else deepcopy(value)
            for key, value in options.items()}


class OccMap:
    """A reusable, configurable occultation map.

    Parameters
    ----------
    projection : str or cartopy.crs.Projection, default='orthographic'
        One of 'orthographic', 'mercator', 'platecarree', or a Cartopy projection.
    **kwargs
        The display options of :func:`plot_occ_map`. ``features=False`` disables
        Natural Earth layers (also useful without downloaded geographic data).
        ``step`` is the trajectory sampling interval in seconds, default 1.

    Notes
    -----
    Configuration and layer methods return ``self`` for chaining. ``apply``
    replaces the event by default; ``append=True`` overlays another event.
    A sequence passed to ``apply`` overlays its events. Extra layers survive
    event replacement and changes of projection. With a fixed ``centerproj``
    or a cylindrical projection, batch maps reuse the same axes and geographic
    artists. Automatic orthographic centering rebuilds axes when needed.

    ``fig`` and ``ax`` expose Matplotlib for additional customization. Artists
    added directly to ``ax`` survive event replacement on the same projection,
    but cannot be replayed after an axes rebuild. Use ``add_line``, ``add_text``
    and ``add_feature`` for layers that must survive rebuilds. Call ``close``
    when finished, or use this object as a context manager.
    """

    def __init__(self, projection='orthographic', **kwargs):
        input_tests.check_kwargs(kwargs, allowed_kwargs=sorted(_MAP_OPTIONS))
        self._options = _copy_map_options(kwargs)
        self._projection = projection
        self._projection_kwargs = {}
        self._fig = None
        self._ax = None
        self._base_key = None
        self._layers = []
        self._events = []
        self._shadows = []
        self._event_artists = []
        self._event_labels = []
        self._event_legend = None
        self._legend_options = None
        self._animation = None
        self._closed = False
        self._validate_projection(projection)

    @staticmethod
    def _validate_projection(projection):
        import cartopy.crs as ccrs

        if isinstance(projection, str):
            if projection.lower() not in {'orthographic', 'mercator', 'platecarree'}:
                raise ValueError('projection must be orthographic, mercator, platecarree or a Cartopy projection')
        elif not isinstance(projection, ccrs.Projection):
            raise TypeError('projection must be a name or a Cartopy projection')

    @property
    def fig(self):
        """The Matplotlib figure (created lazily)."""
        self._ensure_axes()
        return self._fig

    @property
    def ax(self):
        """The Cartopy GeoAxes (created lazily)."""
        self._ensure_axes()
        return self._ax

    def _ensure_axes(self):
        if self._closed:
            raise RuntimeError('This OccMap is closed; create a new map.')
        if self._ax is None:
            center = self._options.get('centerproj', [0, 0])
            if not isinstance(center, EarthLocation):
                center = EarthLocation.from_geodetic(*center)
            self._prepare_axes(center, self._options)

    def _prepare_axes(self, center, options):
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        if self._closed:
            raise RuntimeError('This OccMap is closed; create a new map.')
        config = get_config().occ_map
        projection = self._projection
        if isinstance(projection, str):
            params = dict(self._projection_kwargs)
            if projection.lower() == 'orthographic':
                params.setdefault('central_longitude', center.lon.deg)
                params.setdefault('central_latitude', center.lat.deg)
                projection = ccrs.Orthographic(**params)
            elif projection.lower() == 'mercator':
                projection = ccrs.Mercator(**params)
            else:
                projection = ccrs.PlateCarree(**params)
        resolution = options.get('resolution', config.resolution)
        if resolution not in (1, 2, 3):
            raise ValueError('resolution must be 1 (10m), 2 (50m) or 3 (110m)')
        style = options.get('mapstyle', config.style)
        if style not in (1, 2):
            raise ValueError('mapstyle must be 1 or 2')
        size = np.asarray(options.get('mapsize', config.size_cm), dtype=float)
        if size.shape != (2,) or not np.all(np.isfinite(size)) or np.any(size <= 0):
            raise ValueError('mapsize must contain two positive finite sizes in cm')
        meridians = options.get('meridians', config.meridian_interval)
        parallels = options.get('parallels', config.parallel_interval)
        for name, value in [('meridians', meridians), ('parallels', parallels)]:
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        labels = options.get('labels', config.labels)
        states = options.get('states', config.states)
        features = options.get('features', True)
        key = (projection, resolution, style, labels, states, features, meridians, parallels)
        if self._fig is None:
            self._fig = plt.figure(figsize=size / 2.54, facecolor='w')
        else:
            self._fig.set_size_inches(size / 2.54)
        if self._ax is None or key != self._base_key:
            if self._ax is not None:
                self._ax.remove()
            self._event_artists.clear()
            rect = [0.125, 0.11, 0.775, 0.77] if labels else [-0.001, -0.001, 1.002, 1.002]
            self._ax = self._fig.add_axes(rect, projection=projection)
            self._base_key = key
            if features:
                scale = ['10m', '50m', '110m'][resolution - 1]
                water = '0.9' if style == 1 else cfeature.COLORS['water']
                land = '1.0' if style == 1 else cfeature.COLORS['land']
                self._ax.coastlines(resolution=scale, color='0.3')
                for category, name, color, edge, zorder in [
                    ('physical', 'ocean', water, 'none', 0),
                    ('physical', 'land', land, 'none', 0),
                    ('cultural', 'admin_0_countries', 'none', '0.4', 0.1),
                    ('physical', 'rivers_lake_centerlines', 'none', '0.7', 0),
                    ('physical', 'lakes', '0.7' if style == 1 else water, 'none', 0),
                ]:
                    feature = cfeature.NaturalEarthFeature(category, name, scale)
                    self._ax.add_feature(feature, facecolor=color, edgecolor=edge, zorder=zorder)
                if states:
                    feature = cfeature.NaturalEarthFeature('cultural', 'admin_1_states_provinces', scale)
                    self._ax.add_feature(feature, edgecolor='0.6', facecolor='none', zorder=0.1)
            grid = self._ax.gridlines(xlocs=np.arange(-180, 180.001, meridians),
                                     ylocs=np.arange(-90, 90.001, parallels))
            grid.n_steps = 180
            for method, args, kwargs in self._layers:
                getattr(self._ax, method)(*args, **kwargs)
        self._ax.set_global()
        self._set_limits(options)
        return self._fig, self._ax

    def _set_limits(self, options):
        import cartopy.crs as ccrs

        zoom = options.get('zoom', 1)
        if not np.isfinite(zoom) or zoom <= 0:
            raise ValueError('zoom must be positive and finite')
        geo = options.get('centermap_geo')
        delta = options.get('centermap_delta')
        if geo is not None and delta is not None:
            raise ValueError('User must give "centermap_geo" OR "centermap_delta"')
        if geo is not None:
            cx, cy = self._ax.projection.transform_point(*geo, ccrs.PlateCarree())
            if not np.all(np.isfinite([cx, cy])):
                raise ValueError('Coordinates for centermap_geo are outside the visible range.')
        elif delta is not None:
            if isinstance(self._ax.projection, ccrs.PlateCarree):
                raise ValueError('Use centermap_geo with PlateCarree; centermap_delta is in km.')
            cx, cy = np.asarray(delta) * 1000
        else:
            cx = np.mean(self._ax.get_xlim())
            cy = np.mean(self._ax.get_ylim())
        if geo is not None or delta is not None or zoom != 1:
            if isinstance(self._ax.projection, ccrs.Orthographic):
                dr = const.R_earth.to_value(u.m) / zoom
                width, height = self._fig.get_size_inches()
                dx, dy = dr * max(1, width / height), dr * max(1, height / width)
            else:
                dx = np.diff(self._ax.get_xlim())[0] / (2 * zoom)
                dy = np.diff(self._ax.get_ylim())[0] / (2 * zoom)
            self._ax.set_xlim(cx - dx, cx + dx)
            self._ax.set_ylim(cy - dy, cy + dy)

    def configure(self, **kwargs):
        """Update display options and redraw the current events and layers."""
        input_tests.check_kwargs(kwargs, allowed_kwargs=sorted(_MAP_OPTIONS))
        self._options.update(_copy_map_options(kwargs))
        for event in self._events:
            for key in kwargs:
                event.pop(key, None)
        return self._redraw()

    def projection(self, projection, **kwargs):
        """Change projection; extra keywords go to the Cartopy constructor."""
        self._validate_projection(projection)
        self._projection = projection
        self._projection_kwargs = kwargs
        return self._redraw()

    def zoom(self, factor):
        """Set an absolute zoom factor (1 is the full map)."""
        return self.configure(zoom=factor)

    def add_states(self, **kwargs):
        """Add state/province borders, optionally with Matplotlib styling."""
        if not kwargs:
            return self.configure(states=True)
        import cartopy.feature as cfeature
        scale = ['10m', '50m', '110m'][self._options.get('resolution', get_config().occ_map.resolution) - 1]
        feature = cfeature.NaturalEarthFeature('cultural', 'admin_1_states_provinces', scale)
        return self.add_feature(feature, **({'facecolor': 'none', 'edgecolor': '0.6'} | kwargs))

    def add_feature(self, feature, **kwargs):
        """Add a persistent Cartopy feature."""
        return self._add_layer('add_feature', (feature,), kwargs)

    def add_line(self, x, y, *, coordinates='geo', transform=None, **kwargs):
        """Add a persistent line or markers using Matplotlib plot options.

        ``coordinates='geo'`` interprets x/y as longitude/latitude in degrees.
        ``coordinates='xy'`` uses native projection coordinates (usually metres;
        degrees for PlateCarree). An explicit Cartopy ``transform`` specifies
        a different source CRS. Coordinate types are never guessed.
        """
        import cartopy.crs as ccrs
        if coordinates not in {'geo', 'xy'}:
            raise ValueError('coordinates must be geo or xy')
        if transform is not None:
            kwargs['transform'] = transform
        elif coordinates == 'geo':
            kwargs['transform'] = ccrs.PlateCarree()
        return self._add_layer('plot', (np.array(x, copy=True), np.array(y, copy=True)), kwargs)

    def add_text(self, x, y, text, *, coordinates='geo', **kwargs):
        """Add persistent text in geographic or native projection coordinates."""
        import cartopy.crs as ccrs
        if coordinates not in {'geo', 'xy'}:
            raise ValueError('coordinates must be geo or xy')
        if coordinates == 'geo':
            kwargs.setdefault('transform', ccrs.PlateCarree())
        return self._add_layer('text', (x, y, text), kwargs)

    def _add_layer(self, method, args, kwargs):
        getattr(self.ax, method)(*args, **kwargs)
        self._layers.append((method, args, dict(kwargs)))
        return self

    def _redraw(self):
        events = list(self._events)
        shadows = list(self._shadows)
        self.clear_events()
        if events:
            for event in events:
                self.apply(event, append=True)
        else:
            center = self._options.get('centerproj', [0, 0])
            if not isinstance(center, EarthLocation):
                center = EarthLocation.from_geodetic(*center)
            self._prepare_axes(center, self._options)
        for at, source, event_index, kwargs in shadows:
            self.add_shadow(at, event_index=event_index, **source, **kwargs)
        return self

    @staticmethod
    def _event_parameters(event):
        if isinstance(event, Mapping):
            return dict(event)
        if hasattr(event, 'colnames') and 'Epoch' in event.colnames:
            # PredictRow / astropy.table.Row, including normalized magnitude.
            result = dict(name=event.meta['name'], radius=event.meta['radius'],
                          coord=event['ICRS Star Coord at Epoch'], time=event['Epoch'])
            for target, source in [('ca', 'C/A'), ('pa', 'P/A'), ('vel', 'Vel'),
                                   ('dist', 'Dist'), ('longi', 'long')]:
                result[target] = float(event[source])
            for col in event.colnames:
                if event.columns[col].unit == u.mag:
                    result.update(mag=float(event[col]) + 2.5 * np.log10(abs(result['vel']) / 20), band=col)
                    break
            return result
        raise TypeError('event must be a parameter mapping or a PredictionTable row')

    def apply(self, event=None, *, append=False, **params):
        """Draw an event, a prediction row, or an iterable of events.

        Supply the physical parameters of :func:`plot_occ_map` as a mapping or
        keyword arguments. Per-event options override constructor options.
        ``append=False`` clears previous event artists, retaining extra layers.
        All overlaid events share the first event's projection center.
        Additional events get distinct default track colors. Use ``lncolor``
        and ``label`` to choose a color and legend entry for each event. With
        multiple events, ``labels=True`` replaces single-event annotations with
        a combined legend. Call :meth:`legend` to also show it with labels=False.

        ``at`` selects one or more shadow epochs (ISO strings, Time, or seconds
        from corrected closest approach). ``show_path=False`` draws only the
        shadows; without ``at`` this uses closest approach. ``limb`` supplies a
        Limb, polygon or vertex array in km, relative to the event center, with
        x east and y north. Without it, the shadow is circular with ``radius``.
        ``shadow_kwargs`` accepts Matplotlib fill/edge styling. The full path
        continues to use ``radius``; ``limb`` controls instantaneous silhouettes.
        For changing silhouettes, pass ``limb(time)`` as a callable receiving a
        scalar UTC Time, or ``limbs=[contour, ...]`` with one contour per ``at``.
        Supply only one of ``limb`` and ``limbs``. All requested snapshots are
        resolved and validated before replacing the current map.
        """
        if event is not None and not isinstance(event, Mapping) and not hasattr(event, 'colnames'):
            if isinstance(event, (str, bytes)):
                raise TypeError('event must be a mapping, prediction row, or iterable of events')
            if not append:
                self.clear_events()
            for item in event:
                self.apply(item, append=True, **params)
            return self
        # A table is an iterable; a row has no iterrows method.
        if hasattr(event, 'iterrows'):
            if not append:
                self.clear_events()
            for row in event:
                self.apply(row, append=True, **params)
            return self
        event_params = {} if event is None else self._event_parameters(event)
        event_params.update(params)
        options = dict(self._options, **event_params)
        # Validate before removing the previous event.
        _validate_event(options)
        snapshot = _prepare_snapshot(options)
        if not append:
            self.clear_events()
        if self._events:
            if 'lncolor' not in options:
                import matplotlib as mpl
                colors = mpl.rcParams['axes.prop_cycle'].by_key()['color']
                event_params['lncolor'] = colors[len(self._events) % len(colors)]
                options['lncolor'] = event_params['lncolor']
            if 'ptcolor' not in options:
                event_params['ptcolor'] = options['lncolor']
                options['ptcolor'] = event_params['ptcolor']
            options['centerproj'] = self._center
            first_options = dict(self._options, **self._events[0])
            for key in ('resolution', 'mapstyle', 'labels', 'states', 'features',
                        'meridians', 'parallels', 'mapsize', 'zoom',
                        'centermap_geo', 'centermap_delta'):
                if key in first_options:
                    options[key] = first_options[key]
                else:
                    options.pop(key, None)
        _draw_occ_map(self, _snapshot=snapshot, **options)
        self._events.append(_copy_map_options(event_params))
        if len(self._events) > 1 and options.get('labels', get_config().occ_map.labels):
            # Single-event parameter tables otherwise occupy the same position.
            for artist in self._event_labels:
                if artist in self._event_artists:
                    self._event_artists.remove(artist)
                if artist.axes is not None:
                    artist.remove()
            self._event_labels.clear()
            self._ax.set_title(f'{len(self._events)} occultation paths', fontsize=14)
            if self._legend_options is None:
                self._legend_options = {}
        if self._legend_options is not None:
            self.legend(**self._legend_options)
        return self

    def add_shadow(self, at, *, limb=None, limbs=None, event_index=-1, **kwargs):
        """Add instantaneous shadows to an already applied event.

        Parameters
        ----------
        at : str, Time, number or sequence
            Absolute epochs (ISO/Time), or seconds from the event's corrected
            closest approach. Accepts one or several instants, in any order.
        limb : Limb, shapely Polygon/MultiPolygon, array or callable, optional
            Contour in the sky plane, in km relative to the event center: x is
            east, y is north. Arrays may have shape (N, 2) or (2, N); Quantities
            may use any length unit. A supplied contour keeps its orientation
            and origin. Defaults to the event's limb, or its circular radius.
            A callable receives a scalar UTC Time at each requested instant and
            returns a contour in one of these formats. Its model is not copied.
        limbs : sequence, optional
            One precomputed contour per instant in ``at``, in the same order.
            Mutually exclusive with ``limb``. An explicit source replaces the
            inherited source; otherwise the event's source is used. An inherited
            sequence must also match the number and order of the new instants.
        event_index : int, default=-1
            Index of the applied event to use, including on multi-event maps.
        **kwargs
            Matplotlib polygon styling, e.g. facecolor, edgecolor, alpha,
            linewidth, linestyle and zorder. Overrides ``shadow_kwargs``.

        Notes
        -----
        Shadows survive changes of projection/zoom. Replacing or clearing the
        events removes them. The base map and its night shade are unchanged.
        This does not recalculate the event's full trajectory.
        """
        if not self._events:
            raise ValueError('Apply an event before calling add_shadow.')
        if not isinstance(event_index, (int, np.integer)) or not -len(self._events) <= event_index < len(self._events):
            raise IndexError('event_index must identify an applied event')
        event_index %= len(self._events)
        options = dict(self._options, **self._events[event_index])
        epoch = _event_geometry(options)[0]
        times = _shadow_times(at, epoch)
        # An explicit source replaces the inherited source; otherwise use the
        # event's static limb, time provider, or per-instant sequence.
        source_options = (dict(limb=limb, limbs=limbs) if limb is not None or limbs is not None
                          else {key: options.get(key) for key in ('limb', 'limbs')})
        source = _LimbSource(times, options['radius'], **source_options)
        shapes = tuple(source.at(index) for index in range(len(times)))
        style = dict(options.get('shadow_kwargs', {}), **kwargs)
        artists = _draw_shadows(self.ax, options, times, shapes, style)
        self._event_artists.extend(artists)
        self._shadows.append((deepcopy(at), _copy_map_options(dict(limb=limb, limbs=limbs)),
                              event_index, deepcopy(kwargs)))
        return self

    def legend(self, **kwargs):
        """Show one legend entry per occultation, with Matplotlib legend options.

        Entries use each event's ``label``, or its name and corrected UTC epoch.
        The legend updates when events are appended, replaced or reprojected.
        """
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        self._legend_options = dict(kwargs)
        if self._event_legend is not None:
            if self._event_legend in self._event_artists:
                self._event_artists.remove(self._event_legend)
            self._event_legend.remove()
            self._event_legend = None
        handles = []
        for event in self._events:
            options = dict(self._options, **event)
            epoch = _event_geometry(options)[0]
            label = options.get('label', f"{options['name']} - {epoch.utc.isot} UTC")
            color = options.get('lncolor', 'blue')
            if options.get('show_path', True):
                handles.append(Line2D([], [], color=color, label=label))
            else:
                style = _shadow_style(options, options.get('shadow_kwargs', {}))
                style.pop('label', None)
                handles.append(Patch(label=label, **style))
        if handles:
            self._event_legend = self.ax.legend(handles=handles, **kwargs)
            self._event_artists.append(self._event_legend)
        return self

    def clear_events(self):
        """Remove events while retaining the base map and extra layers."""
        if self._animation is not None:
            if self._animation.event_source is not None:
                self._animation.event_source.stop()
            self._animation = None
        for artist in self._event_artists:
            if artist.axes is not None:
                artist.remove()
        self._event_artists.clear()
        self._event_labels.clear()
        self._event_legend = None
        self._events.clear()
        self._shadows.clear()
        if self._ax is not None:
            self._ax.set_title('')
        return self

    def savemap(self, filename=None, **kwargs):
        """Save without closing; return the output Path.

        ``filename`` may include a directory and extension. Without it, the
        legacy path/nameimg/fmt convention is used. Extra options go to
        ``Figure.savefig`` (including dpi, transparent and bbox_inches).
        """
        options = dict(self._options)
        if self._events:
            options.update(self._events[-1])
        config = get_config().occ_map
        if filename is None:
            default = 'occmap'
            if self._events:
                default = '{}_{}'.format(options['name'], Time(options['time']).isot.replace(':', '_'))
            filename = Path(options.get('path', '.')) / '{}.{}'.format(
                options.get('nameimg', default), options.get('fmt', config.format))
        filename = Path(filename)
        if not filename.suffix:
            filename = filename.with_suffix('.' + kwargs.get('format', options.get('fmt', config.format)))
        filename.parent.mkdir(parents=True, exist_ok=True)
        kwargs.setdefault('dpi', options.get('dpi', config.dpi))
        self.fig.savefig(filename, **kwargs)
        return filename

    def save_maps(self, events, *, path=None, nameimg=None, **kwargs):
        """Yield saved Paths while consuming an event iterable one at a time.

        Reuses the figure, layers and, for a fixed projection, geographic
        artists. A supplied ``nameimg`` gets an index suffix to avoid collisions.
        Otherwise each filename includes the object name, epoch and index.
        Keyword arguments override the events' display/physical parameters.
        """
        for index, event in enumerate(events):
            self.apply(event, **kwargs)
            options = dict(self._options, **self._events[-1])
            base = nameimg or options.get('nameimg')
            if base is None:
                base = '{}_{}'.format(options['name'], Time(options['time']).isot.replace(':', '_'))
            folder = Path(path if path is not None else options.get('path', '.'))
            fmt = options.get('fmt', get_config().occ_map.format)
            yield self.savemap(folder / f'{base}_{index}.{fmt}')

    def animate(self, event=None, *, times=None, start=None, stop=None, step=1,
                interval=50, rotate=True, shadow_color='black', shadow_alpha=0.4,
                **params):
        """Create a Matplotlib FuncAnimation of an occultation.

        Parameters
        ----------
        event : mapping or PredictionTable row, optional
            Event parameters. Defaults to the last applied event.
        times : astropy.time.Time or sequence of seconds, optional
            Absolute frame times, or offsets from the offset-corrected closest
            approach. Must be finite, unmasked, increasing and contain at least
            2 frames.
        start, stop, step : float
            Seconds relative to corrected closest approach, used when ``times``
            is omitted. Defaults cover +/-8000 km of shadow travel. ``stop`` is
            included when it lies on the sampling grid; ``step`` defaults to 1 s.
        interval : float, default=50
            Display delay between frames, in milliseconds, independent of step.
        rotate : bool, default=True
            Track the star-facing hemisphere with an orthographic camera so the
            Earth visibly rotates. False keeps the configured geographic view.
            Both modes compute the shadow using the Earth's time-dependent
            orientation through GCRS/ITRS transformations.
        shadow_color, shadow_alpha
            Default fill styling for the instantaneous silhouette.
        limb : Limb, shapely Polygon/MultiPolygon, array or callable, optional
            Sky-plane silhouette in km, as in :meth:`add_shadow`. A static contour
            keeps its orientation throughout the animation. A callable receives
            each frame's scalar UTC Time and returns its contour. Without a
            source, use circular radius.
        limbs : sequence, optional
            One precomputed contour per frame, ordered as ``times`` or the
            start/stop/step sampling grid. Mutually exclusive with ``limb``.
        shadow_kwargs : dict, optional
            Polygon styles overriding shadow_color/shadow_alpha.
        **params
            Event parameter overrides, as in :meth:`apply`.

        Notes
        -----
        The shadow uses the same constant velocity, distance and position angle
        approximation as the static prediction map.
        The footprint is clipped to the visible Earth disc before conversion to
        geodetic coordinates, including partial contact at the limb. Each frame
        updates the night shade. Frame images are not cached. Keep the returned
        animation alive for interactive display, or call :meth:`save_video`.
        This replaces the currently displayed events. With ``rotate=True`` the
        display projection becomes orthographic and the camera center is set
        independently of ``centerproj``.
        Precomputed contours and the provider's first result are validated
        before replacing the map. Later provider calls are lazy; only the most
        recently resolved contour is cached. Replaying a frame may call the
        provider again, so it should return the same contour for the same epoch.
        Provider errors propagate before removing the last displayed frame.
        """
        from matplotlib.animation import FuncAnimation
        import cartopy.crs as ccrs

        if event is None and all(key in params for key in ('name', 'radius', 'coord', 'time', 'ca', 'pa', 'vel', 'dist')):
            event = {}
        if event is None:
            if not self._events:
                raise ValueError('Apply an event or supply event parameters to animate.')
            event = self._events[-1]
        options = dict(self._options, **self._event_parameters(event))
        options.update(params)
        _validate_event(options)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError('interval must be positive and finite')
        if not np.isfinite(step) or step <= 0:
            raise ValueError('step must be positive and finite')
        epoch, ca, pa, paplus, velocity, distance, star = _event_geometry(options)
        if times is None:
            duration = 8000 / abs(velocity)
            start = -duration if start is None else float(start)
            stop = duration if stop is None else float(stop)
            if not np.all(np.isfinite([start, stop])) or stop <= start:
                raise ValueError('start and stop must be finite, with stop > start')
            count = int(np.floor((stop - start) / step)) + 1
            offsets = start + np.arange(count) * step
            frame_times = epoch + offsets * u.s
        elif isinstance(times, Time):
            if np.any(times.mask):
                raise ValueError('times must contain only unmasked frame times')
            frame_times = times
            offsets = (times - epoch).to_value(u.s)
        else:
            offsets = np.asarray(times, dtype=float)
        if (np.ndim(offsets) != 1 or len(offsets) < 2 or
                not np.all(np.isfinite(offsets)) or np.any(np.diff(offsets) <= 0)):
            raise ValueError('times must contain at least two finite, strictly increasing frame times')
        if times is not None and not isinstance(times, Time):
            frame_times = epoch + offsets * u.s
        centers = _substellar_point(star, frame_times)
        x = distance * ca * np.sin(pa) + offsets * velocity * np.cos(paplus)
        y = distance * ca * np.cos(pa) - offsets * velocity * np.sin(paplus)
        source = _LimbSource(frame_times, options['radius'], limb=options.get('limb'), limbs=options.get('limbs'))
        source.at(0)  # Validate the first contour before replacing an existing map.
        shadow_style = dict(facecolor=shadow_color, edgecolor=shadow_color, alpha=shadow_alpha)
        shadow_style.update(options.get('shadow_kwargs', {}))
        sites = _load_locations(options.get('sites', {}), sites=True)
        countries = _load_locations(options.get('countries', {}))
        self.clear_events()
        if rotate:
            self._projection = 'orthographic'
            self._projection_kwargs = {}
        fixed_center = options.get('centerproj', _substellar_point(star, epoch))
        if not isinstance(fixed_center, EarthLocation):
            fixed_center = EarthLocation.from_geodetic(*fixed_center)
        self._prepare_axes(centers[0] if rotate else fixed_center, options)
        self._events = [dict(options)]

        def update(index):
            shape = source.at(index)
            # Remove only dynamic artists; geographic layers stay cached when
            # the camera is fixed. A rotating camera needs new projected axes.
            for artist in self._event_artists:
                if artist.axes is not None:
                    artist.remove()
            self._event_artists.clear()
            self._prepare_axes(centers[index] if rotate else fixed_center, options)
            ax = self._ax
            before = set(ax.get_children())
            _draw_night(ax, frame_times[index], options.get('alpha', get_config().occ_map.night_alpha))
            _draw_shadow(ax, shape, x[index] * 1000, y[index] * 1000,
                         centers[index], frame_times[index], **shadow_style)
            lon, lat = xy2latlon(x[index] * 1000, y[index] * 1000,
                                centers[index].lon.deg, centers[index].lat.deg, frame_times[index])
            valid = lon < 1e30
            ax.plot(lon[valid], lat[valid], 'o', transform=ccrs.PlateCarree(),
                    color=options.get('ptcolor', 'red'), markersize=4, zorder=5)
            # Sites/countries supplied through legacy options remain visible.
            for name, values in sites.items():
                ax.plot(values[0], values[1], marker=values[5], color=values[4],
                        transform=ccrs.PlateCarree(), zorder=6)
                if options.get('site_name', get_config().occ_map.site_names):
                    ax.text(values[0], values[1], name, transform=ccrs.PlateCarree(), zorder=6)
            for name, values in countries.items():
                ax.text(*values, name, transform=ccrs.PlateCarree(), color='grey')
            ax.text(0.02, 0.98, f"{options['name']}  {frame_times[index].utc.isot} UTC",
                    transform=ax.transAxes, va='top', zorder=10,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            self._event_artists.extend(artist for artist in ax.get_children() if artist not in before)
            return tuple(self._event_artists)

        if self._animation is not None and self._animation.event_source is not None:
            self._animation.event_source.stop()
        self._animation = FuncAnimation(self._fig, update, frames=len(frame_times),
                                        init_func=lambda: update(0), interval=interval,
                                        blit=False, cache_frame_data=False)
        return self._animation

    def save_video(self, filename, event=None, *, fps=20, dpi=None, writer=None,
                   writer_kwargs=None, **kwargs):
        """Save an occultation as MP4 (FFmpeg) or GIF (Pillow); return its Path.

        Extra keywords go to :meth:`animate`. ``writer_kwargs`` configures the
        writer (e.g. codec/bitrate). A writer name or instance may be supplied.
        FFmpeg must be installed for MP4; GIF uses Matplotlib's Pillow writer.
        """
        from matplotlib.animation import writers, AbstractMovieWriter

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('fps must be positive and finite')
        filename = Path(filename)
        if writer is None:
            if filename.suffix.lower() not in {'.gif', '.mp4'}:
                raise ValueError('Use .mp4 or .gif, or supply an explicit writer')
            writer = 'pillow' if filename.suffix.lower() == '.gif' else 'ffmpeg'
        if isinstance(writer, str):
            if not writers.is_available(writer):
                raise RuntimeError(f'Animation writer {writer!r} is unavailable. Install it or save a GIF with Pillow.')
            writer = writers[writer](fps=fps, **(writer_kwargs or {}))
        elif not isinstance(writer, AbstractMovieWriter):
            raise TypeError('writer must be a Matplotlib writer name or instance')
        elif writer_kwargs:
            raise ValueError('writer_kwargs requires a writer name, not an instance')
        animation = self.animate(event, interval=1000 / fps, **kwargs)
        filename.parent.mkdir(parents=True, exist_ok=True)
        animation.save(filename, writer=writer, dpi=dpi or self._options.get('dpi', get_config().occ_map.dpi))
        return filename

    def close(self):
        """Release the figure and stop any interactive animation."""
        import matplotlib.pyplot as plt
        if self._animation is not None and self._animation.event_source is not None:
            self._animation.event_source.stop()
        if self._fig is not None:
            plt.close(self._fig)
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _validate_event(options):
    required = {'name', 'radius', 'coord', 'time', 'ca', 'pa', 'vel', 'dist'}
    missing = required - options.keys()
    if missing:
        raise TypeError('Missing event parameters: ' + ', '.join(sorted(missing)))
    input_tests.check_kwargs(options, allowed_kwargs=sorted(_MAP_OPTIONS | required | {'mag', 'longi'}))
    if not isinstance(options['name'], str):
        raise TypeError('name keyword must be a string')
    for name, unit in [('radius', u.km), ('ca', u.arcsec), ('pa', u.deg),
                       ('vel', u.km / u.s), ('dist', u.AU)]:
        value = u.Quantity(options[name], unit).to_value(unit)
        if np.ndim(value) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite scalar')
        if name == 'radius' and value < 0:
            raise ValueError('radius must be non-negative')
        if name == 'dist' and value <= 0:
            raise ValueError(f'{name} must be positive')
        if name == 'vel' and value == 0:
            raise ValueError('vel must be non-zero')
    for name, default in [('step', 1), ('cpoints', get_config().occ_map.center_point_interval)]:
        value = options.get(name, default)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
    # Also check epoch, coordinates and ephemeris offsets before replacing a map.
    epoch = _event_geometry(options)[0]
    if not isinstance(options.get('show_path', True), (bool, np.bool_)):
        raise TypeError('show_path must be a boolean')
    if options.get('at') is not None:
        _shadow_times(options['at'], epoch)
    if options.get('limb') is not None and options.get('limbs') is not None:
        raise ValueError('Supply limb or limbs, not both')
    if options.get('limb') is not None and not callable(options['limb']):
        _shadow_shape(options['limb'], options['radius'])
    if not isinstance(options.get('shadow_kwargs', {}), Mapping):
        raise TypeError('shadow_kwargs must be a dictionary of polygon styles')


def _event_geometry(options):
    """Shared linear shadow geometry, with ephemeris offsets applied once.

    Returns corrected epoch, CA/PA/direction in radians, km/s, km, and star.
    """
    try:
        star = SkyCoord(options['coord'], frame='icrs', unit=(u.hourangle, u.deg))
    except (ValueError, TypeError) as exc:
        raise KeyError('"star" keyword is not in the format: "hh mm ss.sss dd mm ss.sss" or "hh.hhhhhhhh dd.dddddddd"') from exc
    try:
        epoch = Time(options['time'])
    except (ValueError, TypeError) as exc:
        raise KeyError('"time" keyword is not a iso or isot time format') from exc
    if not star.isscalar or not epoch.isscalar:
        raise ValueError('coord and time must describe a single event')
    pa = Angle(u.Quantity(options['pa'], u.deg)).wrap_at('180d').rad
    paplus = pa - np.pi if pa > np.pi / 2 else pa + np.pi if pa < -np.pi / 2 else pa
    velocity = u.Quantity(options['vel'], u.km / u.s).to_value(u.km / u.s)
    distance = u.Quantity(options['dist'], u.AU).to_value(u.km)
    ca = u.Quantity(options['ca'], u.arcsec).to_value(u.rad)
    off_ra, off_de = u.Quantity(options.get('offset', [0, 0]), u.mas).to_value(u.rad)
    if not np.all(np.isfinite([off_ra, off_de])):
        raise ValueError('offset must contain two finite values in mas')
    ca += off_ra * np.sin(pa) + off_de * np.cos(pa)
    epoch += (off_ra * np.cos(pa) - off_de * np.sin(pa)) * distance / abs(velocity) * u.s
    return epoch, ca, pa, paplus, velocity, distance, star


def _substellar_point(star, time):
    """Geodetic substellar point using the same frames as the legacy map."""
    center = GCRS(star.ra, star.dec, 1 * u.R_earth, obstime=time)
    return center.transform_to(ITRS(obstime=time)).earth_location


def _shadow_times(at, epoch):
    """Normalize absolute epochs or second offsets to a non-empty 1-D Time."""
    if isinstance(at, Time):
        times = at
    elif isinstance(at, str) or np.asarray(at).dtype.kind in 'SU':
        times = Time(at)
    else:
        seconds = u.Quantity(at, u.s).to_value(u.s)
        if np.ndim(seconds) > 1 or not np.all(np.isfinite(seconds)):
            raise ValueError('at must contain finite instants or second offsets in one dimension')
        times = epoch + seconds * u.s
    if times.isscalar:
        times = Time([times])
    if (times.ndim != 1 or not times.size or np.any(times.mask) or
            not np.all(np.isfinite(times.jd))):
        raise ValueError('at must contain at least one finite, unmasked instant')
    return times


def _shadow_shape(limb, radius):
    """Return a valid silhouette in metres; preserve its origin and topology."""
    from shapely.affinity import scale
    from shapely.geometry import Polygon, MultiPolygon
    from sora.body.shape.limb import Limb

    if limb is None:
        radius = u.Quantity(radius, u.km).to_value(u.m)
        if radius == 0:
            return Polygon()
        theta = np.linspace(0, 2 * np.pi, 721)
        return Polygon(np.column_stack((np.cos(theta), np.sin(theta))) * radius)
    if isinstance(limb, Limb):
        polygon = limb.shadow
    elif isinstance(limb, (Polygon, MultiPolygon)):
        polygon = limb
    else:
        vertices = u.Quantity(limb, u.km).to_value(u.km)
        if vertices.ndim == 2 and vertices.shape[0] == 2 and vertices.shape[1] >= 3:
            vertices = vertices.T
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
            raise ValueError('limb vertices must have shape (N, 2) or (2, N), with N >= 3')
        if not np.all(np.isfinite(vertices)):
            raise ValueError('limb vertices must be finite')
        polygon = Polygon(vertices)
    if polygon.is_empty or not polygon.is_valid or not np.isfinite(polygon.area) or polygon.area <= 0:
        raise ValueError('limb must be a valid, non-empty polygon with positive area')
    return scale(polygon, xfact=1000, yfact=1000, origin=(0, 0))


class _LimbSource:
    """Resolve static, sampled or time-dependent silhouettes with bounded caching."""

    def __init__(self, times, radius, *, limb=None, limbs=None):
        if limb is not None and limbs is not None:
            raise ValueError('Supply limb or limbs, not both')
        self.times = times.utc.copy()
        self.radius = radius
        self.provider = limb if callable(limb) else None
        self.limbs = limbs
        self.constant = None
        self._last_index = None
        self._last_shape = None
        if limbs is not None:
            if isinstance(limbs, (str, bytes)) or not isinstance(limbs, (Sequence, np.ndarray)):
                raise TypeError('limbs must be a finite sequence, with one contour per instant')
            if len(limbs) != len(times):
                raise ValueError(f'Expected {len(times)} limbs, one per instant; got {len(limbs)}')
            # Validate precomputed contours before replacing the current map.
            # Keep the original sequence, without a second cache of all shapes.
            for contour in limbs:
                self._convert(contour)
        elif self.provider is None:
            self.constant = _shadow_shape(limb, radius)

    def _convert(self, contour):
        if contour is None or callable(contour):
            raise ValueError('Each supplied or computed limb must be a contour, not None or a function')
        return _shadow_shape(contour, self.radius)

    def at(self, index):
        if self.constant is not None:
            return self.constant
        if index != self._last_index:
            contour = (self.provider(self.times[index].copy()) if self.provider is not None
                       else self.limbs[index])
            shape = self._convert(contour)
            self._last_index, self._last_shape = index, shape
        return self._last_shape


def _prepare_snapshot(options):
    """Resolve snapshots before changing a map, evaluating each provider once."""
    at = options.get('at')
    if at is None:
        if options.get('show_path', True):
            if options.get('limbs') is not None:
                raise ValueError('Supply at when using limbs for snapshots')
            return None
        at = 0
    times = _shadow_times(at, _event_geometry(options)[0])
    source = _LimbSource(times, options['radius'], limb=options.get('limb'), limbs=options.get('limbs'))
    return times, tuple(source.at(index) for index in range(len(times)))


@lru_cache(maxsize=1)
def _earth_disc():
    """Inscribe the clipping disc to avoid roundoff outside xy2latlon's domain."""
    from shapely.geometry import Polygon

    theta = np.linspace(0, 2 * np.pi, 721)
    radius = const.R_earth.to_value(u.m) * (1 - 1e-10)
    return Polygon(np.column_stack((np.cos(theta), np.sin(theta))) * radius)


def _polygon_parts(geometry):
    """Extract area components after clipping, including disjoint contacts."""
    if not geometry.is_empty:
        if geometry.geom_type == 'Polygon':
            yield geometry
        elif hasattr(geometry, 'geoms'):
            for part in geometry.geoms:
                yield from _polygon_parts(part)


def _draw_shadow(ax, shape, x, y, center, time, **kwargs):
    """Clip a sky-plane silhouette (metres) and project all its area components."""
    import cartopy.crs as ccrs
    from shapely.affinity import translate
    from shapely.geometry import Polygon

    footprint = translate(shape, xoff=x, yoff=y).intersection(_earth_disc())
    source = ccrs.AzimuthalEquidistant(central_longitude=center.lon.deg,
                                      central_latitude=center.lat.deg)

    def project_ring(ring):
        points = np.asarray(ring.coords)
        lon, lat = xy2latlon(points[:, 0], points[:, 1], center.lon.deg, center.lat.deg, time)
        return source.transform_points(ccrs.PlateCarree(), lon, lat)[:, :2]

    polygons = []
    for part in _polygon_parts(footprint):
        # Sparse contours need intermediate samples under the nonlinear surface
        # projection. Keep holes and all components of concave/disjoint shadows.
        part = part.segmentize(10_000)
        polygons.append(Polygon(project_ring(part.exterior),
                                [project_ring(ring) for ring in part.interiors]))
    if polygons:
        style = dict(facecolor='black', edgecolor='black', alpha=0.4, zorder=4)
        if 'color' in kwargs:
            style.pop('facecolor')
            style.pop('edgecolor')
        style.update(kwargs)
        return ax.add_geometries(polygons, source, **style)
    return None


def _draw_shadows(ax, options, times, shapes, style):
    """Project silhouettes at requested epochs, without sampling a full track."""
    epoch, ca, pa, paplus, velocity, distance, star = _event_geometry(options)
    offsets = (times - epoch).to_value(u.s)
    x = (distance * ca * np.sin(pa) + offsets * velocity * np.cos(paplus)) * 1000
    y = (distance * ca * np.cos(pa) - offsets * velocity * np.sin(paplus)) * 1000
    centers = _substellar_point(star, times)
    style = _shadow_style(options, style)
    artists = []
    for index, time in enumerate(times):
        artist = _draw_shadow(ax, shapes[index], x[index], y[index], centers[index], time, **style)
        if artist is not None:
            artists.append(artist)
    return artists


def _shadow_style(options, overrides):
    """Match snapshot colors to their event, including on multi-event maps."""
    style = dict(overrides)
    if 'color' not in style:
        color = options.get('lncolor', 'blue')
        style.setdefault('facecolor', color)
        style.setdefault('edgecolor', color)
    style.setdefault('alpha', 0.4)
    return style


def _draw_night(ax, time, alpha):
    import cartopy.crs as ccrs

    if alpha == 0:
        return
    sun = get_sun(time)
    sun_lon = sun.ra - time.sidereal_time('mean', 'greenwich')
    projection = ccrs.Orthographic(central_longitude=sun_lon.deg + 180,
                                  central_latitude=-sun.dec.deg)
    theta = np.deg2rad(np.arange(0, 361, 0.5))
    radius = const.R_earth.to_value(u.m)
    for factor in (1, np.cos(np.deg2rad(18))):
        ax.fill(radius * factor * np.cos(theta), radius * factor * np.sin(theta),
                transform=projection, linewidth=0, color='black', alpha=alpha)


def _load_locations(value, *, sites=False):
    """Read legacy CSV or dictionary locations, decoding all text fields."""
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (str, os.PathLike)) and Path(value).is_file():
        data = np.loadtxt(value, dtype=str, delimiter=',', ndmin=2)
        result = {}
        for row in data:
            if sites:
                name, lon, lat, dx, dy, color, marker = (cell.strip() for cell in row)
                result[name] = [float(lon), float(lat), float(dx), float(dy), color, marker]
            else:
                name, lon, lat = row
                result[name.strip()] = [float(lon), float(lat)]
        return result
    raise TypeError('locations must be a CSV file or a dictionary')


def _plot_track(ax, lon, lat, *args, **kwargs):
    """Plot contiguous surface segments without joining off-Earth gaps."""
    import cartopy.crs as ccrs

    valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) < 1e30) & (np.abs(lat) < 1e30)
    _plot_segments(ax, lon, lat, valid, *args, transform=ccrs.Geodetic(), **kwargs)


def _plot_segments(ax, x, y, valid, *args, **kwargs):
    """Plot valid contiguous segments without feeding NaNs to Cartopy."""
    indices = np.flatnonzero(valid)
    for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if segment.size:
            ax.plot(x[segment], y[segment], *args, **kwargs)


def xy2latlon(x, y, loncen, latcen, time):
    """Calculates longitude and latitude from projected positions x and y.

    Parameters
    ----------
    x : `int`, `float`, array
        Projected position in x, in the GCRS, in meters.

    y : `int`, `float`, array
        Projected position in y, in the GCRS, in meters.

    loncen : `int`, `float`
        Center longitude of projection, in degrees.

    latcen : `int`, `float`
        Center latitude of projection, in degrees.

    time : `astropy.time.Time`
        Time of the projection.

    Returns
    -------
    lon, lat : `numpy.ndarray`
        Longitude and latitude, in degrees, whose projection at loncen and
        latcen results in x and y.
    """
    x, y, loncen, latcen, jd1, jd2 = np.broadcast_arrays(
        np.atleast_1d(x), np.atleast_1d(y), loncen, latcen, time.jd1, time.jd2)
    shape = x.shape
    x, y, loncen, latcen = (value.ravel() for value in (x, y, loncen, latcen))
    times = Time(jd1.ravel(), jd2.ravel(), format='jd', scale=time.scale)
    r = const.R_earth.to_value(u.m)
    valid = np.isfinite(x) & np.isfinite(y) & (x*x + y*y <= r*r)
    lon = np.full(x.shape, 1e31)
    lat = np.full(y.shape, 1e31)
    if np.any(valid):
        times = times[valid]
        site_cen = EarthLocation(loncen[valid]*u.deg, latcen[valid]*u.deg)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AstropyWarning)
            gcrs_cen = site_cen.get_itrs(obstime=times).transform_to(GCRS(obstime=times))
            center_frame = SkyOffsetFrame(origin=gcrs_cen)
            transverse_x, transverse_y = x[valid], y[valid]
            depth = np.sqrt(r*r - transverse_x**2 - transverse_y**2)
            for _ in range(4):
                new_pos = SkyCoord(depth*u.m, transverse_x*u.m, transverse_y*u.m,
                                   representation_type='cartesian', frame=center_frame)
                n_itrs = new_pos.transform_to(GCRS(obstime=times)).transform_to(ITRS(obstime=times))
                site = n_itrs.earth_location
                site = EarthLocation(site.lon, site.lat, 0)
                gcrs_site = site.get_itrs(obstime=times).transform_to(GCRS(obstime=times))
                depth = gcrs_site.transform_to(center_frame).cartesian.x.to_value(u.m)
        lon[valid], lat[valid] = site.lon.deg, site.lat.deg
    return lon.reshape(shape), lat.reshape(shape)


def latlon2xy(lon, lat, loncen, latcen):
    """Calculates projected x and y coordinates from longitude and latitude.

    Parameters
    ----------
    lon : `int`, `float`, array
        Longitude to calculate projection.

    lat : `int`, `float`, array
        Latitude to calculate projection.

    loncen : `int`, `float`
        Center longitude of projection, in degrees.

    latcen : `int`, `float`
        Center latitude of projection, in degrees.

    Returns
    -------
    x, y : `numpy.ndarray`
        Projection of lon, lat at loncen, latcen, in the ITRS (meters).
    """
    site_cen = EarthLocation(loncen*u.deg, latcen*u.deg)
    itrs_cen = site_cen.get_itrs()

    lon = np.array(lon, ndmin=1)
    lat = np.array(lat, ndmin=1)
    site = EarthLocation(lon*u.deg, lat*u.deg, height=0*u.m)
    itrs_site = site.get_itrs()

    target = itrs_site.transform_to(SkyOffsetFrame(origin=itrs_cen))
    y = target.cartesian.y.to(u.m).value
    z = target.cartesian.z.to(u.m).value
    k = np.where(target.cartesian.x.to(u.m).value < 0.0)
    y[k] = 1e+31
    z[k] = 1e+31
    return y, z


def plot_occ_map(name, radius, coord, time, ca, pa, vel, dist, mag=0, longi=0, **kwargs):
    """Plots the map of the occultation.

    Parameters
    ----------
    name : `str`
        Name of the object.

    radius : `int`, `float`
        Radius of the object, in km.

    coord : `str`, `astropy.coordinates.SkyCoord`
        Coordinates of the star (``"hh mm ss.sss dd mm ss.sss"`` or
        ``"hh.hhhhhhhh dd.dddddddd"``).

    time : `str`, `astropy.time.Time`
        Instant of Closest Approach (iso or isot format).

    ca : `int`, `float`
        Closest Approach Distance, in arcsec.

    pa : `int`, `float`
        Position Angle at C/A, in degrees.

    vel : `int`, `float`
        Velocity of the event, in km/s.

    dist : `int`, `float`
        Object distance at C/A, in AU.

    mag : `int`, `float`, default=0
        Mag* = Normalized magnitude to vel=20km/s.

    longi : `int`, `float`, default=0
        East longitude of sub-planet point, deg, positive towards East.

    band : `str`, default='G'
        Photometric band name used in the map labels.

    nameimg : `str`, optional
        Change the name of the saved image.

    path : `str`, default='.'
        Path to a directory where to save map.

    resolution : `int`, optional
        Cartopy feature resolution. When omitted, uses the configured value.
        ``1`` means a resolution of "10m"; ``2`` means "50m"; and ``3`` means
        "110m".

    states : `bool`, optional
        If True, plots the states borders of the countries. The states
        of some countries will only be shown depending on the resolution.
        When omitted, uses the configured value.

    zoom : `int`, `float`, default=1
        Zooms in or out of the map.

    centermap_geo : `list`, default=None
        Center the map given coordinates in longitude and latitude. It must be
        a list with two numbers.

    centermap_delta : `list`, default=None
        Displace the center of the map by a displacement in X and Y, in km.
        It must be a list with two numbers.

    centerproj : `list`, optional
        Rotates the Earth to show occultation with the center projected at a
        given longitude and latitude. It must be a list with two numbers.

    labels : `bool`, optional
        Plots text above and below the map with the occultation parameters.
        When omitted, uses the configured value.

    meridians : `int`, `float`, optional
        Plots lines representing the meridians for the given interval, in
        degrees. When omitted, uses the configured value.

    parallels : `int`, `float`, optional
        Plots lines representing the parallels for the given interval, in
        degrees. When omitted, uses the configured value.

    sites : `dict`, `str`, optional
        Plots site positions in map. It must be a python dictionary where the
        key is the `name` of the site, and the value is a list with `longitude`,
        `latitude`, `delta_x`, `delta_y`, `color` and `marker`. `delta_x` and
        `delta_y` are displacement, in km, from the point position of the site
        in the map and the `name`. `color` is the color of the point. `marker` is
        the symbols used for each station following matplotlib.pyplot properties.

    site_name : `bool`, optional
        If True, plots the names of the given sites. Otherwise, plots only the
        points. When omitted, uses the configured value.

    site_box_alpha : `int`, `float`, optional
        Sets the transparency of a box surrounding each station name. 0 equals to
        transparent, and 1 equals to opaque. When omitted, uses the configured
        value.

    countries : `dict`, `str`, optional
        Plots the names of countries. It must be a python dictionary where the
        key is the name of the country and the value is a list with longitude
        and latitude of the lower left part of the text.

    offset : `list`, default=[0.0, 0.0]
        Applies an offset to the ephemeris, calculating new CA and instant of
        CA. It is a pair of `delta_RA*cosDEC` and `delta_DEC`.

    mapstyle : `int`, optional
        Define the color style of the map. When omitted, uses the configured
        value. ``1`` is the black and white scale; ``2`` is a colored map.

    error : `int`, `float`
        Ephemeris error in mas. It plots a dashed line representing radius + error.

    ercolor : `str`
        Changes the color of the lines of the error bar.

    ring : `int`, `float`
        Plots a dashed line representing the location of a ring. It is given
        in km, from the center.

    rncolor : `str`
        Changes the color of ring lines.

    atm : `int`, `float`
        Plots a dashed line representing the location of an atmosphere. It is
        given in km, from the center.

    atcolor : `str`
        Changes the color of atm lines.

    chord_delta : `list`
        List with distances from center to plot chords.

    chord_geo : `2d-list`
        List with pairs of coordinates to plot chords.

    chcolor : `str`, default='grey'
        Color of the line of the chords.

    heights : `list`, optional
        It plots a circular dashed line showing the locations where the observer
        would observe the occultation at a given height above the horizons.
        This must be a list.

    hcolor : `str`
        Changes the color of the height lines.

    mapsize : `list`, optional
        The size of the figure, in cm. When omitted, uses the configured value.
        It must be a list with two values.

    cpoints : `int`, `float`, optional
        Interval for the small points marking the center of shadow, in seconds.
        When omitted, uses the configured value.

    ptcolor : `str`
        Change the color of the center points.

    alpha : `float`, optional
        The transparency of the night shade, where 0.0 is full transparency and
        1.0 is full black. When omitted, uses the configured value.

    fmt : `str`, optional
        The format used to save the image. When omitted, uses the configured
        value. It is parsed directly by `matplotlib.pyplot`.

    dpi : `int`, optional
        Resolution in "dots per inch". When omitted, uses the configured value.

    lncolor : `str`
        Changes the color of the line that represents the limits of the shadow
        over Earth.

    outcolor : `str`
        Changes the color of the lines that represents the limits of the shadow
        outside Earth.

    nscale : `int`, `float`, optional
        Arbitrary scale for the size of the name of the site. When omitted,
        uses the configured value.

    cscale : `int`, `float`, optional
        Arbitrary scale for the name of the country. When omitted, uses the
        configured value.

    sscale : `int`, `float`, optional
        Arbitrary scale for the size of point of the site. When omitted, uses
        the configured value.

    pscale : `int`, `float`, optional
        Arbitrary scale for the size of the points that represent the center of
        the shadow. When omitted, uses the configured value.

    arrow : `bool`, optional
        If True, it plots the arrow with the occultation direction. When
        omitted, uses the configured value.

    projection : `str`, `cartopy.crs.Projection`, optional
        Map projection, default 'orthographic'. Also accepts 'mercator',
        'platecarree', or a Cartopy projection instance.

    step : `float`, default=1
        Trajectory sampling interval in seconds. Larger values give coarser,
        faster maps. This is independent of the center point interval.

    features : `bool`, default=True
        Draw Natural Earth geographic layers. Set False to work without those
        datasets. Extra layers can be added through :class:`OccMap`.

    at : str, Time, number or sequence, optional
        Draw instantaneous shadows at absolute epochs (ISO/Time) or second
        offsets from the corrected closest approach. Each instant includes
        Earth's rotation. Omitted by default for a path-only map.

    show_path : bool, default=True
        Draw the full path. False draws only instantaneous shadows, defaulting
        to closest approach when ``at`` is omitted.

    limb : Limb, shapely Polygon/MultiPolygon, array or callable, optional
        Instantaneous contour in km relative to the event center, x east and
        y north. Arrays may be (N, 2) or (2, N). Defaults to circular radius.
        This does not change the radius-based full trajectory boundaries.
        A callable receives each snapshot's scalar UTC Time and returns its
        contour, allowing time-dependent shapes and orientations.

    limbs : sequence, optional
        One precomputed contour per instant in ``at``, in the same order.
        Supply only one of ``limb`` and ``limbs``.

    shadow_kwargs : dict, optional
        Matplotlib polygon styles such as facecolor, edgecolor and alpha.


    Notes
    -----
    Required parameters to plot an occultation map: 'name', 'radius', 'coord',
    'time', 'ca', 'pa', 'vel', and 'dist'.

    The parameters 'mag' and 'longi' are optional and only printed in label.
    All other remaining parameters can be used to further customize the Map
    configuration.

    When producing the map, only one of 'centermap_geo' or 'centermap_delta'
    options can be used at a time.
    """
    with OccMap(**kwargs) as occ_map:
        occ_map.apply(name=name, radius=radius, coord=coord, time=time, ca=ca,
                      pa=pa, vel=vel, dist=dist, mag=mag, longi=longi)
        filepath = occ_map.savemap()
        print(f'{filepath.name} generated')


def _draw_occ_map(self, name, radius, coord, time, ca, pa, vel, dist, mag=0, longi=0, _snapshot=None, **kwargs):
    import cartopy.crs as ccrs

    input_tests.check_kwargs(kwargs, allowed_kwargs=sorted(_MAP_OPTIONS))

    map_config = get_config().occ_map

    data, corrected_ca, _, _, _, _, star = _event_geometry(dict(
        name=name, radius=radius, coord=coord, time=time, ca=ca, pa=pa,
        vel=vel, dist=dist, **kwargs))
    ca1 = (corrected_ca * u.rad).to(u.arcsec)
    radius = u.Quantity(radius, u.km)
    occs = dict(stars=star, posa=u.Quantity(pa, u.deg),
                vel=u.Quantity(vel, u.km/u.s), dist=u.Quantity(dist, u.AU),
                magG=mag, longi=longi)
    band = str(kwargs.get('band', 'G'))

    mapstyle = kwargs.get('mapstyle', map_config.style)
    step = kwargs.get('step', 1)
    mapsize = kwargs.get('mapsize', map_config.size_cm)*u.cm
    erro = kwargs.get('error', None)
    ring = kwargs.get('ring', None)
    atm = kwargs.get('atm', None)
    cpoints = kwargs.get('cpoints', map_config.center_point_interval)
    labels = kwargs.get('labels', map_config.labels)
    nscale = kwargs.get('nscale', map_config.site_name_scale)
    cscale = kwargs.get('cscale', map_config.country_name_scale)
    sscale = kwargs.get('sscale', map_config.site_marker_scale)
    pscale = kwargs.get('pscale', map_config.center_marker_scale)
    heights = np.asarray(kwargs.get('heights', []))
    alpha = kwargs.get('alpha', map_config.night_alpha)
    site_box_alpha = kwargs.get('site_box_alpha', map_config.site_box_alpha)
    if 'centermap_geo' in kwargs and 'centermap_delta' in kwargs:
        raise ValueError('User must give "centermap_geo" OR "centermap_delta"')
    zoom = kwargs.get('zoom', 1)
    if zoom <= 0:
        raise ValueError('zoom can not be equal or smaller than 0.')
    off_ra, off_de = u.Quantity(kwargs.get('offset', [0.0, 0.0]), u.mas)
    arrow = kwargs.get('arrow', map_config.arrow)
    site_name = kwargs.get('site_name', map_config.site_names)
    chord_delta = np.array(kwargs.get('chord_delta', []), ndmin=1)*u.km
    chord_geo = kwargs.get('chord_geo', [])
    if len(chord_geo) > 0:
        try:
            b = np.array(chord_geo, ndmin=2)
            chord_geo = b.reshape(len(b), 2)
        except (ValueError, TypeError):
            raise ValueError('chord_geo must a set of pairs with longitude and latitude')
        chord_geo = EarthLocation(*chord_geo.T)

    sites = _load_locations(kwargs.get('sites', {}), sites=True)
    countries = _load_locations(kwargs.get('countries', {}))

    show_path = kwargs.get('show_path', True)
    shadow_times, shadow_shapes = (None, None) if _snapshot is None else _snapshot
    view_time = data if show_path else shadow_times[0]
    center_map = _substellar_point(occs['stars'], view_time)
    centert = True
    if 'centerproj' in kwargs.keys():
        if type(kwargs['centerproj']) == EarthLocation:
            center_map = kwargs['centerproj']
        elif np.array(kwargs['centerproj']).shape == (2,):
            center_map = EarthLocation.from_geodetic(*kwargs['centerproj'], 0.0)
        else:
            raise TypeError('centerproj must be an Astropy EarthLocation Object or an array with Longitude and Latitude only')
        centert = False
    self._center = center_map
    _, axf = self._prepare_axes(center_map, kwargs)
    before = set(axf.get_children())
    # Native sky-plane coordinates are meaningful only in the star-facing
    # orthographic view. All other views use the geographic surface tracks.
    outside = (isinstance(self._projection, str)
               and self._projection.lower() == 'orthographic'
               and 'centerproj' not in kwargs
               and not self._projection_kwargs)
    if kwargs.get('zoom', 1) > 1:
        centert = False
    limits = kwargs.get('centermap_geo', kwargs.get('centermap_delta'))
    if zoom != 1:
        limits = [0, 0] if limits is None else limits
    lx, ux = axf.get_xlim()
    ly, uy = axf.get_ylim()
    r = const.R_earth.to_value(u.m)
    ptcolor = 'black' if mapstyle == 1 else 'red'
    lncolor = 'blue'
    ercolor = 'blue' if mapstyle == 1 else 'red'
    rncolor = 'blue' if mapstyle == 1 else 'black'
    atcolor = rncolor
    outcolor = 'red'
    hcolor = 'black'
    chcolor = 'gray'
    bordx = r*np.cos(np.arange(0, 361, 0.5)*u.deg)
    bordy = r*np.sin(np.arange(0, 361, 0.5)*u.deg)
    # A shared map has one background epoch, defined by its first event.
    if not self._events:
        _draw_night(axf, view_time, alpha)

    ptcolor = kwargs.get('ptcolor', ptcolor)
    lncolor = kwargs.get('lncolor', lncolor)
    ercolor = kwargs.get('ercolor', ercolor)
    rncolor = kwargs.get('rncolor', rncolor)
    atcolor = kwargs.get('atcolor', atcolor)
    outcolor = kwargs.get('outcolor', outcolor)
    hcolor = kwargs.get('hcolor', hcolor)
    chcolor = kwargs.get('chcolor', chcolor)

    if show_path:
        # calculates path
        vec = np.arange(0, 8000 / abs(occs['vel'].value), step)
        vec = np.sort(np.concatenate((vec, -vec[1:]), axis=0))
        pa = Angle(occs['posa'])
        pa.wrap_at('180d', inplace=True)
        if pa > 90*u.deg:
            paplus = pa - 180*u.deg
        elif pa < -90*u.deg:
            paplus = pa + 180*u.deg
        else:
            paplus = pa
        deltatime = vec*u.s
        datas1 = data + deltatime
        centers = _substellar_point(star, datas1)

        dista = (occs['dist'].to(u.km)*ca1.to(u.rad)).value*u.km
        ax = dista*np.sin(pa) + (deltatime*occs['vel'])*np.cos(paplus)
        by = dista*np.cos(pa) - (deltatime*occs['vel'])*np.sin(paplus)

        def draw_boundary(displacement, color, linestyle='-', outside_track=True):
            x = (ax + displacement * np.sin(paplus)).to_value(u.m)
            y = (by + displacement * np.cos(paplus)).to_value(u.m)
            lon, lat = xy2latlon(x, y, centers.lon.deg, centers.lat.deg, datas1)
            _plot_track(axf, lon, lat, color=color, linestyle=linestyle)
            if outside and outside_track:
                _plot_segments(axf, x, y, lon > 1e30, color=outcolor,
                               linestyle=linestyle, clip_on=not centert, zorder=-0.2)

        draw_boundary(-radius, lncolor)
        draw_boundary(radius, lncolor)

        # plots chords_delta
        for val in chord_delta:
            draw_boundary(val, chcolor, outside_track=False)

        # plots chords_geo
        for coord_geo in chord_geo:
            xt, yt = latlon2xy(coord_geo.lon.deg, coord_geo.lat.deg, centers.lon.value, centers.lat.value)*u.m
            val = np.sqrt((xt-ax)**2 + (yt-by)**2)
            k = val.argmin()
            ang = np.arctan2((yt-by)[k], (xt-ax)[k])
            val = np.sign(np.sin(ang))*val[k]
            draw_boundary(val, chcolor, outside_track=False)

        # Uncertainty, rings and atmosphere share the same geometric projection.
        boundaries = []
        if erro is not None:
            errd = occs['dist'].to(u.km) * u.Quantity(erro, u.mas).to_value(u.rad)
            boundaries.append((radius + errd, ercolor))
        if ring is not None:
            boundaries.append((u.Quantity(ring, u.km), rncolor))
        if atm is not None:
            boundaries.append((u.Quantity(atm, u.km), atcolor))
        for extent, color in boundaries:
            draw_boundary(-extent, color, '--')
            draw_boundary(extent, color, '--')

        # plots center points
        vec = np.arange(0, 8000 / abs(occs['vel'].value), cpoints)
        deltatime = np.sort(np.concatenate((vec, -vec[1:]), axis=0))*u.s
        axc = dista*np.sin(pa) + (deltatime*occs['vel'])*np.cos(paplus)
        byc = dista*np.cos(pa) - (deltatime*occs['vel'])*np.sin(paplus)
        if outside:
            axf.plot(axc.to(u.m).value, byc.to(u.m).value, 'o', color=ptcolor, clip_on=(not centert),
                     markersize=mapsize[0].value*pscale*8.0/46.0, zorder=-0.2)

        datas2 = data + deltatime
        centers_p = _substellar_point(star, datas2)
        clon1, clat1 = xy2latlon(axc.to(u.m).value, byc.to(u.m).value, centers_p.lon.value, centers_p.lat.value, datas2)
        j = np.where(clon1 < 1e+30)
        axf.plot(clon1[j], clat1[j], 'o', transform=ccrs.Geodetic(), color=ptcolor, clip_on=True,
                 markersize=mapsize[0].value*pscale*8.0/46.0)

        center = _substellar_point(star, data)
        xp = [(dista.to(u.m)*np.sin(pa)).value]
        yp = [(dista.to(u.m)*np.cos(pa)).value]
        loncen, latcen = xy2latlon(xp, yp, center.lon.value, center.lat.value, data)
        j = np.where(loncen < 1e+30)
        if j[0].size > 0:
            axf.plot(loncen[j], latcen[j], 'o', transform=ccrs.Geodetic(), color=ptcolor, clip_on=True,
                     markersize=mapsize[0].value*pscale*24.0/46.0)
        elif outside:
            axf.plot(xp, yp, 'o', color=ptcolor, clip_on=False, markersize=mapsize[0].value*pscale*24.0/46.0)

        # plots the heights
        if 'heights' in kwargs.keys():
            for h in heights:
                lonb, latb = xy2latlon(bordx * np.cos(h * u.deg), bordy * np.cos(h * u.deg), center.lon.value,
                                       center.lat.value, data)
                _plot_track(axf, lonb, latb, linestyle='dotted', color=hcolor)

        # plots the direction arrow
        if arrow and isinstance(axf.projection, ccrs.Orthographic):
            if limits is None:
                dx = 1000000*(np.sin(paplus+90*u.deg)*np.sign(occs['vel'])).value
                dy = 1000000*(np.cos(paplus+90*u.deg)*np.sign(occs['vel'])).value
                axf.annotate('', xy=(5500000+dx, -5500000+dy), xycoords='data',
                             xytext=(5500000, -5500000), textcoords='data',
                             arrowprops=dict(facecolor='black', shrink=0.05),
                             horizontalalignment='right', verticalalignment='top', annotation_clip=False
                             )
            else:
                dx = (1000000/zoom) * (np.sin(paplus + 90 * u.deg) * np.sign(occs['vel'])).value
                dy = (1000000/zoom) * (np.cos(paplus + 90 * u.deg) * np.sign(occs['vel'])).value
                axf.annotate('', xy=(lx + (ux-lx)*0.9 + dx, ly + (uy-ly)*0.1 + dy), xycoords='data',
                             xytext=(lx + (ux-lx)*0.9, ly + (uy-ly)*0.1), textcoords='data',
                             arrowprops=dict(facecolor='black', shrink=0.05),
                             horizontalalignment='right', verticalalignment='top', annotation_clip=False
                             )

    if shadow_times is not None:
        _draw_shadows(axf, dict(kwargs, name=name, radius=radius, coord=coord,
                              time=time, ca=ca, pa=occs['posa'], vel=vel, dist=dist),
                      shadow_times, shadow_shapes, kwargs.get('shadow_kwargs', {}))

    # plots the countries names
    for country in countries.keys():
        axf.text(countries[country][0], countries[country][1], country, transform=ccrs.Geodetic(),
                 weight='bold', color='grey', fontsize=30*cscale, family='monospace')

    # plots the sites
    for site in sites.keys():
        s = EarthLocation.from_geodetic(sites[site][0], sites[site][1], 0.0*u.km)
        site_lon = np.ravel(s.lon.deg)[0]
        site_lat = np.ravel(s.lat.deg)[0]
        axf.plot(site_lon, site_lat, transform=ccrs.Geodetic(), marker=sites[site][5],
                 markersize=mapsize[0].value*sscale*10.0/46.0, color=sites[site][4])
        if site_name:
            xt, yt = axf.projection.transform_point(site_lon, site_lat, ccrs.PlateCarree())
            if not np.all(np.isfinite([xt, yt])):
                continue
            # Convert physical label offsets for angular PlateCarree axes.
            scale_x = scale_y = 1000.0
            if isinstance(axf.projection, ccrs.PlateCarree):
                scale_y = np.rad2deg(1000.0 / r)
                scale_x = scale_y / max(abs(np.cos(np.deg2rad(site_lat))), 1e-6)
            axf.text(xt + sites[site][2]*scale_x, yt + sites[site][3]*scale_y, site, weight='bold',
                     fontsize=25*nscale, family='monospace', 
                     bbox={'facecolor': 'white', 'alpha': site_box_alpha, 'pad': 2, 'edgecolor':'none'})

    # Define the title and label of the output
    title = ('Object        Diam   Tmax   dots <> ra_offset_dec\n'
             '{:10s} {:4.0f} km  {:5.1f}s  {:g} s <>{:+6.1f} {:+6.1f} \n'.
             format(name, 2*radius.value, (2*radius/np.absolute(occs['vel'])).value,
                    cpoints, off_ra.value, off_de.value))
    labelx = ("\n year-m-d    h:m:s UT     ra__dec__J2000__candidate    C/A    P/A    vel   Delta   {}*  long\n"
              "{}  {} {} {:6.3f} {:6.2f} {:6.2f}  {:5.2f} {:5.1f}  {:3.0f}".
              format(band, data.iso, occs['stars'].ra.to_string(unit='hour', precision=4, pad=True, sep=' '),
                     occs['stars'].dec.to_string(unit='deg', precision=3, alwayssign=True, pad=True, sep=' '),
                     ca1.value, occs['posa'].value, occs['vel'].value, occs['dist'].value, occs['magG'], occs['longi']))

    # plots the map
    if labels:
        if show_path:
            axf.set_title(title, family='monospace', weight='bold', fontsize=22)
        else:
            stamp = (shadow_times[0].utc.isot + ' UTC' if len(shadow_times) == 1
                     else f'{len(shadow_times)} instants')
            axf.set_title(f'{name} - shadow at {stamp}', fontsize=14)
        footer = axf.text(0.5, -0.1, labelx, va='bottom', ha='center', rotation='horizontal', rotation_mode='anchor',
                          transform=axf.transAxes, family='monospace', weight='bold', fontsize=22)
        self._event_labels.append(footer)
    self._event_artists.extend(artist for artist in axf.get_children() if artist not in before)
