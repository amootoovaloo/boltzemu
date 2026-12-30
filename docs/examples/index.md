# Examples

Complete analyses with boltzemu, from the data to the posterior of the parameters. The
[tutorials](../tutorials/README.md) each teach one part of boltzemu; the examples put the parts together.

<figure markdown>
![S8 against the matter density: the Fisher forecast of KiDS-1000, broad and tilted, and the contours of Planck, narrow and higher](../assets/examples/kids1000_planck_fisher.webp){ width="560" loading=lazy }
<figcaption markdown>A Fisher forecast of KiDS-1000 from boltzemu, and Planck 2018, with 68% and 95% contours.</figcaption>
</figure>

<div class="bz-nowrap" markdown>

| Example | Data | What it shows |
|:---|:---|:---|
| [A synthetic survey](synthetic.md) | Simulated cosmic shear | Fisher, NUTS and emcee compared |
| [KiDS-1000](kids1000.md) | Real cosmic shear | $S_8$ from NUTS, against the published result and Planck |

</div>

The code is in the [`examples/`](https://github.com/amootoovaloo/boltzemu/tree/main/examples) folder of the
repository, with a README for each example. To begin with your own survey, start from the synthetic one: it is a single
notebook and needs no data.
