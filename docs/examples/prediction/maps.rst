Plotting occultation maps
~~~~~~~~~~~~~~~~~~~~~~~~~

Configurable maps with OccMap
=============================

``OccMap`` separates map configuration, extra layers, event drawing and saving.
It accepts the display options described below for ``plot_occ_map`` and exposes
``fig`` and ``ax`` for Matplotlib customization. Configuration methods can be
chained. The existing ``plot_occ_map`` function still saves a map immediately
and closes its figure, with the same signature and filename convention.

.. code:: python

   from sora.prediction import OccMap, plot_occ_map

   event = dict(
       name='Example', radius=300, coord='12 00 00 -20 00 00',
       time='2025-01-01 00:00:00', ca=0.1, pa=30, vel=20, dist=10,
   )

   with OccMap(resolution=3, labels=False) as occ_map:
       occ_map.add_states()
       occ_map.add_line([-50, -40], [-20, -30], color='green', linewidth=2)
       occ_map.add_text(-45, -25, 'Observatory', color='darkgreen')
       occ_map.zoom(3)
       occ_map.projection('mercator')
       occ_map.apply(event)
       occ_map.savemap('maps/custom.png')

   # Existing direct calls remain valid.
   plot_occ_map(**event, nameimg='direct', resolution=3)

``add_line(x, y)`` defaults to longitude/latitude in degrees. Use
``coordinates='xy'`` for native projection coordinates (metres for orthographic
and Mercator, degrees for PlateCarree), or ``transform=`` with a Cartopy source
CRS. Coordinates are not inferred from their values. Supported projection names
are ``'orthographic'``, ``'mercator'`` and ``'platecarree'``; a Cartopy projection
object is also accepted. Constructor parameters can be passed when changing
projection, for example ``occ_map.projection('mercator', central_longitude=-60)``.
For geographic centering, use ``configure(centermap_geo=[lon, lat], zoom=3)``.

Lines, texts and features added through the class survive event replacement and
projection changes. Additional artists placed directly on ``occ_map.ax`` survive
while that axes is reused; changing projection creates new axes, so those direct
customizations must be applied again. ``savemap`` returns the output ``Path`` and
leaves the figure open. The context manager closes it; outside a ``with`` block,
call ``close()`` when finished.

Multiple events and batches
==========================

``apply(event)`` replaces the previous event and keeps the extra layers.
``apply(event, append=True)`` overlays another event; ``apply([event1, event2])``
overlays a sequence. A ``PredictionTable`` row can be used in place of a parameter
dictionary, and a whole table can be passed to overlay its events. Overlays share
the first event's projection center and base map options. The stars, bodies,
epochs, velocities and other physical parameters may differ between events.
Additional events receive different default track colors. ``lncolor`` chooses an
explicit color, and ``label`` chooses the event's legend text. With ``labels=True``,
multiple events get a combined legend instead of overlapping parameter tables.
Call ``legend()`` to also display event identification when ``labels=False``.
The night shade corresponds to the first event; set ``alpha=0`` to omit it when
comparing occultations at different epochs.

.. code:: python

   another_event = dict(
       name='Another body', radius=50, coord='03 00 00 +30 00 00',
       time='2025-02-15 03:00:00', ca=-0.2, pa=75, vel=-15, dist=3,
   )
   with OccMap(projection='mercator', resolution=3, labels=False) as occ_map:
       occ_map.apply(event, lncolor='blue', label='Occultation A')
       occ_map.apply(another_event, append=True, lncolor='orange', label='Occultation B')
       occ_map.legend(loc='lower left')
       occ_map.savemap('maps/combined.png')

       # Equivalent sequence form, with automatic colors and name/epoch labels:
       occ_map.apply([event, another_event]).legend()

For separate output files, replace the current event within a loop:

.. code:: python

   events = [event, dict(event, ca=-0.1, time='2025-01-01 00:10:00')]
   with OccMap(centerproj=[-40, -20], resolution=3, labels=False) as occ_map:
       occ_map.add_line([-50, -40], [-20, -30], color='green')
       for index, parameters in enumerate(events):
           occ_map.apply(parameters)
           occ_map.savemap(f'maps/event_{index}.png')

       # A lazy helper also accepts generators and prediction tables.
       for filename in occ_map.save_maps(events, path='maps', nameimg='batch'):
           print(filename)

The batch helper consumes one event at a time and adds an index to each filename.
The figure is reused and previous event artists are removed. With a fixed
``centerproj`` or a cylindrical projection, the geographic artists and axes are
also reused. Automatic orthographic centering creates new axes when the event's
view changes. Cartopy caches the geographic data. ``PredictionTable.plot_occ_map``
also reuses a map internally while preserving its existing output names.
``step`` controls trajectory sampling in seconds (default 1); a larger value
reduces calculation time at the cost of coarser tracks. ``features=False`` omits
Natural Earth layers, allowing drawing without those geographic datasets.

Instantaneous shadows and non-circular limbs
===========================================

``at`` selects one or more instants at which to draw the shadow. Set
``show_path=False`` to draw only those silhouettes. Instants may be ISO strings,
``astropy.time.Time`` values, or seconds from the offset-corrected closest approach.
When ``show_path=False`` and ``at`` is omitted, the instant is closest approach.
The shadow position includes Earth's rotation at the selected epoch. For a
snapshot-only map, the automatic camera and night shade use the first selected
instant; a map containing the full path retains its closest-approach background.

.. code:: python

   from sora.body.shape import Limb

   # An asymmetric silhouette in the sky plane, in km: x east, y north.
   limb = Limb([[-200, -100], [300, -100], [80, 250], [-200, -100]])

   with OccMap(resolution=3, labels=False) as occ_map:
       occ_map.apply(
           event, at='2025-01-01 00:00:30', show_path=False, limb=limb,
           shadow_kwargs={'facecolor': 'orange', 'edgecolor': 'black', 'alpha': 0.5},
       )
       occ_map.savemap('maps/snapshot.png')

       # Full trajectory plus three silhouettes, using second offsets.
       occ_map.apply(event, at=[-60, 0, 60], limb=limb)
       occ_map.savemap('maps/path_and_shadows.png')

       # Or add them incrementally, with independent styling.
       occ_map.apply(event)
       occ_map.add_shadow(-60, limb=limb, facecolor='blue', alpha=0.3)
       occ_map.add_shadow(0, limb=limb, facecolor='orange', alpha=0.5)
       occ_map.add_shadow(60, limb=limb, facecolor='green', alpha=0.3)
       occ_map.savemap('maps/three_instants.png')

``limb`` accepts a SORA ``Limb`` (including one obtained from ``Shape3D.get_limb``),
a Shapely ``Polygon``/``MultiPolygon``, or a vertex array shaped ``(N, 2)`` or
``(2, N)``. Numeric coordinates use kilometres; a vertex array with Astropy length
units is converted automatically. The contour must enclose a valid, nonzero area.
It is interpreted relative to the event center and keeps its supplied orientation
and origin: no recentering, rescaling, mirroring or additional position-angle
rotation is applied. Prepare a shape model's viewing orientation before passing
its ``Limb``. Without a contour, the event's circular ``radius`` is used.

All connected components and holes are retained. If a concave silhouette touches
Earth in several separate regions, all those regions are plotted. Partial contact
is clipped to the visible Earth disc. Sparse straight contour edges are sampled
before the nonlinear projection to the surface.

``add_shadow`` does not recompute the full path. Its additions survive zoom and
projection changes and are removed when the events are replaced or cleared. On a
multi-event map, ``event_index=0`` selects the first event; the default ``-1``
selects the last one. The map's existing night shade remains unchanged.
The full trajectory boundaries continue to use ``radius``; ``limb`` controls the
instantaneous silhouettes, including in videos.

The direct compatibility function supports these options too:

.. code:: python

   plot_occ_map(**event, at=30, show_path=False, limb=limb, nameimg='snapshot')

Time-dependent silhouettes
==========================

For a changing silhouette, pass a callable as ``limb``. It receives a scalar
``astropy.time.Time`` in UTC for each requested snapshot or animation frame and
returns a ``Limb``, polygon or vertex array in the same coordinates and units as
a static contour. Numeric time offsets are measured from the event's corrected
closest-approach epoch. Absolute ``Time`` values specify the observation instants
directly; providers receive those same instants converted to UTC.

This synthetic example rotates a triangle in the sky plane to demonstrate the
interface; it does not represent a physical body's spin model:

.. code:: python

   import astropy.units as u
   from astropy.time import Time
   from shapely.geometry import Polygon
   from shapely.affinity import rotate

   reference = Time(event['time'])
   triangle = Polygon([[-200, -100], [300, -100], [80, 250]])

   def limb_at_time(time):
       angle = (time - reference).to_value(u.s) * 0.5  # degrees
       return rotate(triangle, angle, origin=(0, 0))

   with OccMap(resolution=3, labels=False) as occ_map:
       occ_map.apply(event, at=[-60, 0, 60], show_path=False, limb=limb_at_time)
       occ_map.savemap('maps/changing_shadows.png')
       occ_map.save_video(
           'maps/changing_shadows.gif', event, limb=limb_at_time,
           start=-60, stop=60, step=5, rotate=False,
       )

For an existing ``Body`` with its ephemeris, reference frame and shape configured,
a provider can recompute its viewing orientation and limb at each epoch:

.. code:: python

   def body_limb_at_time(time):
       orientation = body.get_orientation(time=time, observer='geocenter')
       return body.shape.get_limb(
           sub_observer=orientation['sub_observer'],
           pole_position_angle=orientation['pole_position_angle'],
       )

   # Pass limb=body_limb_at_time to apply, add_shadow, animate or save_video.

Alternatively, ``limbs=[contour1, contour2, ...]`` supplies precomputed contours.
There must be exactly one contour per instant in ``at`` or per animation frame,
in the same order. This separate parameter avoids confusing a single contour's
vertex array with a sequence of contours. Supply only one of ``limb`` and
``limbs``; sequence entries and provider results must be valid contours.

.. code:: python

   times = reference + [-60, 0, 60] * u.s
   contours = [limb_at_time(time) for time in times]
   with OccMap(resolution=3, labels=False) as occ_map:
       occ_map.apply(event, at=times, show_path=False, limbs=contours)
       occ_map.save_video(
           'maps/precomputed.gif', event, times=times, limbs=contours,
           fps=2, rotate=False,
       )

Snapshots resolve all requested contours before changing the map. Animations
validate precomputed contours or the first provider result before replacing the
map, then call a provider as frames are drawn. Only its most recent result is
cached; the provider may be called again when replaying or saving frames, and
should return the same silhouette for the same epoch. Provider objects and their
models are retained without copying. A provider failure leaves the last displayed
frame intact and propagates the exception.

``add_shadow`` accepts both forms too. An explicit ``limb`` or ``limbs`` replaces
the event's inherited source. Without an explicit source, an inherited sequence
is paired with the new instants by position and must have the same length.

Occultation videos
==================

.. code:: python

   with OccMap(resolution=3, labels=False) as occ_map:
       occ_map.save_video(
           'maps/occultation.mp4', event,
           start=-400, stop=400, step=5, fps=20, dpi=100,
       )

       # A fixed geographic camera, using the same time-dependent geometry.
       occ_map.projection('mercator')
       occ_map.save_video(
           'maps/occultation.gif', event,
           start=-200, stop=200, step=10, fps=10, rotate=False,
       )

``start``, ``stop`` and ``step`` describe physical seconds relative to the
offset-corrected closest approach. ``fps`` controls playback speed. Alternatively,
``times`` accepts increasing second offsets or an ``astropy.time.Time`` array.
MP4 requires FFmpeg; GIF uses Pillow. Writer options such as codec and bitrate can
be supplied through ``writer_kwargs``. ``animate`` returns a Matplotlib
``FuncAnimation`` for interactive display; keep a reference to that object.

By default, the camera tracks the star-facing hemisphere in an orthographic view,
making Earth's rotation visible. With ``rotate=False``, the configured projection
and geographic camera remain fixed. In both cases the shadow position is computed
at each frame's epoch using GCRS/ITRS transformations, and the night shade is
updated. The shadow is clipped at the Earth limb, including partial ingress and
egress. Persistent extra layers remain visible. Frame images are not cached;
FFmpeg streams frames, while Pillow holds GIF frames in memory during encoding.

The animation shares the static map's constant velocity, distance and position
angle approximation. It uses a circular occulting body by default, or the same
``limb`` and ``limbs`` formats as instantaneous snapshots. A static contour keeps
its shape and sky-plane orientation throughout the video. Use a callable or
precomputed contours to include changing body orientation. For example,
``occ_map.save_video('maps/limb.mp4', event, limb=limb_at_time, start=-60, stop=60)``.
It displays the
instantaneous shadow; rings, atmospheric boundaries, error bands and chord tracks
are static-map overlays and are not animated. Ephemeris offsets are applied to
both the closest approach and its epoch.

Direct plotting options
=======================

To generate prediction or post-fit occultation maps, the function to be
used is *sora.prediction.plot_occ_map(*). This function receives many
required parameters that states the orientation and path of the
occultation. When using this function within sora.occ_fit.plot_occ_map()
or sora.Prediction.plot_occ_map() all the required parameters are
automatically send to the original function. But the user is still able
to pass many kwargs are used to configure the occultation map. Without
any configuration parameter, the map will have the plain view of the
Earth and path. For example.

.. code:: python

   ### from a Prediction Table of Phoebe
   occs.plot_occ_map()
   ## Phoebe_2018-06-19T04:36:56.400.png generated

.. image:: ../../images/maps/map_0.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 1:** Occultation map of Phoebe, plain view, default configuration.

-  nameimg: Change the name of the imaged saved.

   .. code:: python

      occs.plot_occ_map(nameimg='Phoebe_teste')
      ## Phoebe_teste.png generated

-  resolution: Identify the type of cartopy feature resolution. "1"
   means a resolution of "10m", "2" a resolution of "50m" and "3" a
   resolution of "100m". The default is "2". .

   .. code:: python

      occs.plot_occ_map(resolution=1)
      occs.plot_occ_map(resolution=3)

.. image:: ../../images/maps/map_1a.png
  :width: 46%
  :align: left
  :alt: Example Map
.. image:: ../../images/maps/map_1b.png
  :width: 46%
  :align: right
  :alt: Example Map

**Figure 2:** Maps with feature resolution 1 = 10m (left) and 3 = 100m 
(right).


-  states: Plots the state division of the countries. The states of some
   countries will only be shown depending on the resolution. For
   instance, USA states are shown for all resolutions, but Brazilian
   states will be shown only for resolution equal to "1" or "2". This is
   a cartopy characteristics and cannot be changed. Default=True.

   .. code:: python

      occs.plot_occ_map(states=True)
      occs.plot_occ_map(states=False)

-  zoom: Zooms in or out of the map. It must be a number. For the number
   given in zoom, the dimensions of the map will be divided by that
   number. For instance, if zoom=2, it will be shown the Earth divided
   by 2 in X and Y. Default=1. .

   .. code:: python

      occs.plot_occ_map(zoom=2)
      occs.plot_occ_map(zoom=0.5)

.. image:: ../../images/maps/map_2a.png
  :width: 46%
  :align: left
  :alt: Example Map
.. image:: ../../images/maps/map_2b.png
  :width: 46%
  :align: right
  :alt: Example Map

**Figure 3:** Maps with zoom=2 (left) and zoom=0.5 (right).

-  centermap_geo: Center the map given coordinates in longitude and
   latitude. It must be a list with two numbers. Default=None. If
   coordinate is on the other side of the map, it gives an error.
   (left).

-  centermap_delta: Displace the center of the map given displacement in
   X and Y, in km. It must be a list with two numbers. Default=None.
   (right).

   centermap_geo and centermap_delta are only a displacement on original
   projection. If Earth rotation is needed, please see centerproj.

   .. code:: python

      occs.plot_occ_map(centermap_geo=[0,-40], zoom=2)
      # Center the map on longitude=0.0 deg and latitude=-40 deg.
      occs.plot_occ_map(centermap_delta=[5000,-1000], zoom=2)
      # Displace the center of the map 5000 km East and 1000 km South

.. image:: ../../images/maps/map_3a.png
  :width: 46%
  :align: left
  :alt: Example Map
.. image:: ../../images/maps/map_3b.png
  :width: 46%
  :align: right
  :alt: Example Map

**Figure 4:** Maps centered on longitude=0.0º and latitude=-40º (left) 
and with center displaced by 5000 km East and 1000 km South (right)

-  centerproj: Rotates the Earth to show occultation with the center
   projected at a given longitude and latitude. (left).

-  labels: Plots text above and below the map with the occultation
   parameters. Default=True. (right).

-  meridians and parallels: Plots lines representing the meridians and
   parallels given such interval. Default=30 for both parameters. So it
   will plot lines representing these values each 30º. (right).

   .. code:: python

      occs.plot_occ_map(centerproj=[0,-40])
      # Rotate to center the map projection on longitude=0.0 deg and latitude=-40 deg.
      occs.plot_occ_map(labels=False, meridian=10, parallels=10, zoom=2)
      # Displace the center of the map 5000 km East and 1000 km South

.. image:: ../../images/maps/map_4.png
  :width: 800
  :align: left
  :alt: Example Map

**Figure 5:** Map with rotated projection to longitude=0.0º and 
latitude=-40º. 


.. image:: ../../images/maps/map_5.png
  :width: 800
  :align: right
  :alt: Example Map

**Figure 6:** Map without labels, with meridians and parallels 
each 10º.


-  sites: Plots site positions in map. It must be a python dictionary
   where the key is the name of the site, and the value is a list with
   longitude, latitude, delta_x, delta_y and color. *delta_x* and
   *delta_y* are displacement, in km, from the point of the site in the
   map and the name. *color* is the color of the point. (left).

-  countries: Plots the names of countries. It must be a python
   dictionary where the key is the name of the country and the value is
   a list with longitude and latitude of the lower left part of the
   text. (right).

   .. code:: python

      sites = {}
      sites['Foz'] = [ -54.5936, -25.4347, 10, 10, 'blue']
      sites['SOAR'] = [ -70.73919, -30.238027, 10,10,'green']
      sites['La Silla'] = [-70.7393888, -29.254611, 10,10,'blue']
      occs.plot_occ_map(zoom=5, labels=False, sites=sites)

      countries = {}
      countries['Brazil'] = [-52.5983973, -23.5570511]
      countries['Argentina'] = [-67.2088692, -35.1237852]
      occs.plot_occ_map(zoom=3, labels=False, countries=countries, states=False)

.. image:: ../../images/maps/map_6.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 7:** Map with the location of sites.

.. image:: ../../images/maps/map_7.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 8:**  Map with the name of countries (right)

-  offset: applies an offset to the ephemeris, calculating new CA and
   instant of CA. It is a pair of delta_RA*cosDEC and delta_DEC. (left).

-  mapstyle: Define the color style of the map. 1 is the default black
   and white scale. 2 is a colored map. (right).

   .. code:: python

      occs.plot_occ_map(zoom=3, offset=[-40,50])
      # Applies offsets of -40 mas in Delta_alpha_cos_delta and 50 mas in Delta_delta
      occs.plot_occ_map(zoom=3, mapstyle=2)
      # Plots a colored map, without offset

.. image:: ../../images/maps/map_8.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 9:** Map with an offset applied.

.. image:: ../../images/maps/map_9.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 10:** Map with colours.

-  error: Ephemeris error in mas. It plots a dashed line representing
   radius + error. To change the color of these lines, the name of the
   color must be given to lncolor. (left).

-  ring: Similarly to error, it plots a dashed line representing the
   location of a ring. It is given in km, from the center. To change the
   color of these lines, the name of the color must be given to rncolor.

-  atm: Similarly to error, it plots a dashed line representing the
   limit of an atmosphere. It is given in km, from the center. To change
   the color of these lines, the name of the color must be given to
   atmcolor.

-  heights: It plots a circular dashed line showing the locations where
   the observer would observe the occultation at a given height above
   the horizons. This must be a list. To change the color of these
   lines, the name of the color must be given to hcolor. (right).

   .. code:: python

      occs.plot_occ_map(zoom=3, labels=False, error=15)
      # Shows an error bar of 15 mas
      occs.plot_occ_map(heights=[30])
      # Shows where the observer will see the occultation with a 30deg height above the horizons.

.. image:: ../../images/maps/map_10.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 11:** Map showing the error bar.

.. image:: ../../images/maps/map_11.png
  :width: 800
  :align: center
  :alt: Example Map

**Figure 12:**  Map with the location that would observe the event 
with 30º above the horizons.

-  mapsize: The size of figure, in cm. It must be a list with two
   values. Default = [46.0, 38.0].

-  cpoints: Interval for the small points marking the center of shadow,
   in seconds. Default=60. To change the color of these points, the name
   of the color must be given to ptcolor.

-  alpha: The transparency of the night shade, where 0.0 is full
   transparency and 1.0 is full black. Default = 0.2.

-  fmt: The format to save the image. It is parsed directly by
   matplotlib.pyplot. Default = ’png’.

-  dpi: "Dots per inch". It defines the quality of the image. Default =
   100.

-  nscale, cscale, sscale and pscale: Arbitrary scale for the size for
   the name of the site, for the name of the country, for the size of
   point of the site, and the size of the points that represent the
   center of the shadow, respectively. This scale is arbitrary and is
   proportional to the size of the image.

-  lncolor, outcolor: To change the color of the line that represents
   the limits of the shadow over Earth and the color of the lines that
   represents the limits of the shadow outside Earth, respectively.
