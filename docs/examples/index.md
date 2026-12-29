# Examples

Complete analyses with boltzemu, from the data to the posterior of the parameters. The
[tutorials](../tutorials/README.md) each teach one part of boltzemu; the examples put the parts together.

<figure markdown>
![S8 against the matter density: the contours of KiDS-1000 from boltzemu, broad, and those of Planck, narrow and higher](../assets/examples/kids1000_s8_omega_m.webp){ width="560" loading=lazy }
<figcaption markdown>The KiDS-1000 posterior from boltzemu, its Fisher forecast, and Planck 2018.</figcaption>
</figure>

<div class="bz-nowrap" markdown>

| Example | Data | What it shows |
|:---|:---|:---|
| [A synthetic survey](synthetic.md) | Simulated cosmic shear | Fisher, NUTS and emcee compared |
| [KiDS-1000](kids1000.md) | Real cosmic shear | $S_8$ from NUTS, against Planck |

</div>

The code is in the [`examples/`](https://github.com/amootoovaloo/boltzemu/tree/main/examples) folder of the
repository, with a README for each example. To begin with your own survey, start from the synthetic one: it is a single
notebook and needs no data.
