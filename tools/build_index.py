"""Write docs/index.html from the demo and tutorial descriptions below. Run:  python tools/build_index.py"""
import html
from pathlib import Path

R=Path(__file__).resolve().parents[1]
def key(c,t,k=""): return f'<span class="key" style="--c:var(--{c})"><i class="{k}"></i>{t}</span>'
def sl(i,label,lo,hi,step,v): return f'<label class="ctl"><span>{label}<b id="{i}-v"></b></span><input type="range" id="{i}" min="{lo}" max="{hi}" step="{step}" value="{v}"></label>'
def demo(id,h,intro,plots,controls,read,tries,src,tut,first=False):
    split=' split' if len(plots)==2 and not id=='pulse' else ''
    P=''.join(f'<div><p class="plot-title">{t} {k}</p><canvas id="{c}" {a} aria-label="{al}"></canvas></div>' for t,k,c,a,al in plots)
    head=f'<h2 id="{id}-h">{h}</h2><p>{intro}</p>'
    return f'''<section class="demo{' first' if first else ''}" id="{id}" aria-labelledby="{id}-h">
{head}
<div class="face"><div class="plots{split}">{P}</div>
<div class="controls">{controls}</div>
<div class="readout" aria-live="off">{read}</div></div>
<div class="try"><ul>{''.join(f'<li>{t}</li>' for t in tries)}</ul><p class="src">{src}<br><a href="tutorials/{tut}.html">Open the tutorial</a></p></div>
</section>'''
ro=lambda l,i: f'<span>{l} <strong id="{i}"></strong></span>'
D=[]
D.append(demo('threshold','Where do you put the threshold?','Blue is what the detector outputs when only noise is present. Orange is what it outputs when the signal is there too. Drag the line: everything to its right gets called a detection.',
 [('Detector output',key('blue','noise only')+key('orange','signal present'),'th-a','class="drag" tabindex="0"','Two bell curves with a draggable threshold. Arrow keys move the threshold.'),
  ('Every threshold at once',key('orange','ROC curve'),'th-b','class="pick"','Receiver operating characteristic with the current operating point')],
 sl('th-d','Signal strength d',0,5,.1,2)+'<button id="th-draw">Run 500 trials</button><button id="th-clear">Clear</button>',
 ro('False alarms','th-pfa')+ro('Detections','th-pd')+ro('Measured in trials','th-emp'),
 ['Set the signal strength to 0. The curve becomes the diagonal, which is what guessing gets you.','Hold false alarms near 1% and find the strength needed for 90% detection.','No threshold improves both numbers. Only more signal energy does.'],
 'Kay II, Ch. 3–4','06_neyman_pearson',True))
D.append(demo('pulse','Find the pulse','A chirp is hidden in the top trace. The matched filter slides a copy of the pulse along the data and correlates. All the energy of the pulse then lands in one sample.',
 [('Received data',key('data','data')+key('orange','the hidden pulse (revealed)'),'pu-a','class="pick"','Noisy received samples; click to move the pulse'),
  ('Matched filter output',key('blue','output, in noise standard deviations')+key('ink','threshold for one false alarm in 1,000 records'),'pu-b','','Matched filter output with a peak at the pulse')],
 sl('pu-s','SNR per sample (dB)',-20,5,.5,-5)+sl('pu-l','Pulse length',16,256,8,128)+'<button id="pu-new">New noise</button><button id="pu-show">Reveal pulse</button>',
 ro('Energy-to-noise ratio','pu-e')+ro('Peak at sample','pu-p')+ro('True position','pu-t')+ro('Verdict','pu-v'),
 ['At −5 dB the pulse is hard to see in the data. Press “New noise” a few times and watch the output find it anyway.','Halve the pulse length: you lose 3 dB, exactly as if you had halved the power.','Click the data to move the pulse.'],
 'Kay II, §4.3 and §7.5','06_neyman_pearson'))
D.append(demo('cfar','A threshold that follows the noise','Radar noise is never uniform. Each cell here gets its own threshold, computed from its neighbours. Click the profile to add a target, and click a target to remove it.',
 [('Power against range',key('data','received power')+key('blue','CFAR threshold')+key('orange','detection','dot')+key('ink','target (hollow if missed)','dot'),'cf-a','class="pick"','Range profile with an adaptive threshold')],
 '<label class="ctl"><span>Noise estimate</span><select id="cf-k"><option value="ca">Cell average (CA)</option><option value="go">Greatest of (GO)</option><option value="so">Smallest of (SO)</option><option value="os">Ordered statistic (OS)</option></select></label>'+sl('cf-n','Training cells',8,48,4,24)+sl('cf-g','Guard cells',0,12,2,4)+sl('cf-p','False-alarm design',-6,-1,.5,-4)+sl('cf-e','Clutter step (dB)',0,30,1,15)+'<button id="cf-new">New noise</button>',
 ro('Targets found','cf-f')+ro('False alarms on screen','cf-fa')+ro('False-alarm rate near the step','cf-e2')+ro('Rate elsewhere','cf-e3'),
 ['The two close targets hide each other from the cell average. Switch to the ordered statistic.','“Smallest of” also separates them. Look at its false-alarm rate beside the clutter step to see the cost.','Targets leak into the cells beside them. Set guard cells to 0 and that leakage counts as noise, which raises the threshold right at the target.'],
 'Kay II, Ch. 9','08_cfar_change'))
D.append(demo('bound','How well can you measure a frequency?','The Cramér-Rao bound is the smallest error any unbiased estimator can have. The best estimator follows it as the signal weakens, until suddenly it does not.',
 [('One noisy record: how well each frequency fits',key('blue','fit energy')+key('ink','true frequency'),'bo-a','','Periodogram of one noisy record'),
  ('Error against SNR',key('blue','estimator')+key('ink','lower bound'),'bo-b','class="pick"','Root mean square error against signal to noise ratio, compared with the Cramér-Rao bound')],
 sl('bo-n','Samples N',16,128,8,32)+sl('bo-s','SNR (dB)',-15,15,1,-4)+'<button id="bo-new">New noise</button>',
 ro('This estimate misses by','bo-m')+ro('Bound on the RMS error','bo-c')+ro('Simulated trials per point','bo-t'),
 ['Lower the SNR and press “New noise” until a different peak wins. That is an outlier, and outliers cause the jump.','Double N. The bound drops by about 2.8 times, and the breakdown moves to a lower SNR.','The bound knows only about the main peak, so it gives no warning.'],
 'Kay I, Ch. 3 and Ch. 7','02_crlb_mvu'))
D.append(demo('array','Two transmitters, one antenna array','Two signals on the same frequency arrive from slightly different directions. A row of antennas can tell them apart, but how well depends on what you do with the data.',
 [('Where the power seems to come from',key('orange','plain beamformer')+key('aqua','Capon')+key('blue','MUSIC')+key('ink','true directions'),'ar-a','','Spatial spectrum from three direction-finding methods')],
 sl('ar-m','Antennas',4,16,1,8)+sl('ar-s','Separation',1,30,1,8)+sl('ar-p','SNR per antenna',-10,30,1,10)+sl('ar-n','Snapshots',10,500,10,100)+'<label class="ctl"><span>Signals</span><select id="ar-c"><option value="0">Independent</option><option value="1">Coherent (multipath)</option></select></label><button id="ar-new">New noise</button>',
 ro('Beamwidth of this array','ar-bw')+ro('Beamformer','ar-1')+ro('Capon','ar-2')+ro('MUSIC','ar-3'),
 ['With the separation below the beamwidth, the plain beamformer merges the two into one peak. Capon and MUSIC find both.','Lower the SNR to 0 dB and Capon gives up first. Then cut the snapshots to 10 and MUSIC fails too. Both depend on a good covariance estimate.','Switch to coherent signals, as when one is a reflection of the other. No method finds the true directions any more, and Capon and MUSIC lose their sharp peaks.'],
 'Kay II, Ch. 13','14_complex_arrays'))
D.append(demo('bayes','What should you believe after N samples?','You are measuring a constant level in noise. The prior says what you believed beforehand, and each sample pulls the posterior toward the data.',
 [('Belief about the level',key('data','prior')+key('aqua','data alone')+key('blue','posterior')+key('ink','truth'),'ba-a','class="pick"','Prior, likelihood and posterior densities')],
 sl('ba-m','Prior mean',-3,3,.1,-1.5)+sl('ba-s','Prior spread σ',.1,3,.1,.8)+sl('ba-r','Noise σ',.2,5,.1,2)+'<button id="ba-1">Add a sample</button><button id="ba-10">Add 10</button><button id="ba-0">Start over</button>',
 ro('Samples','ba-n')+ro('Weight on the data','ba-w')+ro('Posterior mean','ba-pm')+ro('Posterior σ','ba-ps'),
 ['Be stubbornly wrong: prior mean −3, spread 0.1. How many samples change your mind?','Be vague: spread 3. The posterior sits on the data almost at once.','Click the plot to move the true level.'],
 'Kay I, Ch. 10–11','05_bayesian_wiener'))
D.append(demo('gh','Two numbers that make a filter','A balloon climbs at 5 metres a second and its GPS is noisy. The filter predicts, compares, and moves a fraction g of the way toward each reading, correcting its climb rate by a fraction h.',
 [('Altitude error',key('data','GPS readings','dot')+key('blue','filter')+key('ink','burst'),'gh-a','','Error of the raw readings and of the g-h filter over time')],
 sl('gh-g','g: trust in each reading',0.02,1,0.01,0.2)+sl('gh-rate','h: how fast the rate adapts',-3,-0.3,0.05,-1.7)+sl('gh-n','Sensor noise',5,40,1,15)+sl('gh-q','Or let Kalman choose: unsteadiness',-3,1.5,0.1,-1)+'<label class="ctl"><span>Flight</span><select id="gh-s"><option value="0">Steady climb</option><option value="1">Bursts at 70 s</option></select></label><button id="gh-new">New noise</button>',
 ro('Raw GPS error','gh-e0')+ro('Filter, steady climb','gh-e1')+ro('Filter, 20 s after the burst','gh-e2'),
 ['Turn g and h down and the line smooths out. Turn them up and it chases the dots.','Switch to the flight that bursts. Small gains that worked so well now leave the filter far behind.','Move the unsteadiness slider. It sets g and h to the values a Kalman filter would compute from the two noise levels.'],
 'Labbe, ch. 1','00a_gh_filter'))
D.append(demo('train','Where is the train?','A train runs round a loop of 24 sections. Its only sensor says whether it is in a tunnel, and is sometimes wrong. The bars are the filter’s belief about where the train is.',
 [('Belief in each track section',key('blue','belief')+key('ink','tunnel')+key('orange','the train, if revealed','dot'),'tr-a','','Bar chart of the belief over 24 track sections')],
 '<button id="tr-step">Step</button><button id="tr-play">Pause</button><button id="tr-show">Reveal the train</button><button id="tr-new">New train</button>'+sl('tr-p','Sensor is right',50,100,1,90)+sl('tr-k','Odometer slips',0,40,2,10),
 ro('Tick','tr-t')+ro('Sensor says','tr-s')+ro('Best guess','tr-b')+ro('Belief within one section of the train','tr-n'),
 ['Watch a new train. The belief starts flat, splits into a few candidates, and settles as the pattern of tunnels rules the others out.','Reveal the train and look for readings marked wrong. One lie dents the belief and the next readings repair it.','Set the sensor to 50%. It now says nothing, and the belief melts back to flat.'],
 'Labbe, ch. 2','00b_discrete_bayes'))
D.append(demo('kalman','Draw a path and track it','Draw anywhere in the frame. Noisy fixes appear along your path, and a constant-velocity Kalman filter tries to follow them.',
 [('Your path',key('ink','path')+key('data','fixes','dot')+key('blue','filter, with 2σ circles')+key('orange','smoother'),'ka-a','class="draw"','Drawing area showing path, noisy measurements and Kalman filter track')],
 sl('ka-r','Measurement noise σ',1,40,1,12)+sl('ka-q','Assumed agility q',-3,3,.1,.9)+'<label class="ctl"><span>Smoother</span><select id="ka-sm"><option value="0">Hidden</option><option value="1">Shown</option></select></label><button id="ka-new">New noise</button><button id="ka-reset">Example path</button>',
 ro('Error of the fixes','ka-e0')+ro('Error of the filter','ka-e1')+ro('Mean NIS (2 is honest)','ka-nis')+ro('Verdict','ka-v'),
 ['Draw a sharp corner with agility set low. The filter sails past it, because it was told targets cannot turn.','Raise the agility until the filter just copies the fixes. Somewhere between lies the least error.','NIS needs no knowledge of the true path, so it works on real data too.'],
 'Kay I, Ch. 13. Simon, Ch. 5, 9, 10. Wang &amp; Guan, Ch. 7','09_kalman'))
D.append(demo('robust','What if the model is wrong?','A target gets an unexpected shove at step 100. The Kalman filter assumes a certain agility. The UFIR filter assumes nothing about the noise and just fits the last N points. The H∞ filter starts from Kalman’s assumption but prepares for the worst case.',
 [('Position error',key('blue','Kalman')+key('orange','UFIR')+key('aqua','H∞'),'ro-a','','Position error of three filters over time')],
 sl('ro-q','Kalman agility vs truth',-4,2,.1,-2)+sl('ro-n','UFIR memory N',3,60,1,20)+sl('ro-t','H∞ caution θ',0,1,.01,.7)+sl('ro-k','Size of the shove',0,10,.5,4)+'<button id="ro-new">New noise</button>',
 ro('RMS error: Kalman','ro-e1')+ro('UFIR','ro-e2')+ro('H∞','ro-e3')+'<span id="ro-note"></span>',
 ['Set the relative agility to ×1 and the shove to 0. Now the Kalman filter is optimal and nothing beats it on average.','Set it far too low, then add the shove. Kalman recovers slowly, while UFIR forgets the shove after N steps.','Raise θ. H∞ keeps its gain up, until it demands the impossible and no solution exists.'],
 'Simon, Ch. 11. Shmaliy &amp; Zhao, Ch. 6','11_robust_filters'))
D.append(demo('particles','Lost robot, a few thousand guesses','The robot knows how it moves and measures only its distance to the beacons. Every dot is a guess at where it is. No Gaussian could describe the ring that one beacon gives you.',
 [('Map',key('blue','guesses','dot')+key('orange','robot','dot')+key('ink','estimate','dot')+key('aqua','beacon (click to switch)','dot'),'pa-a','class="pick"','Map with particles, a robot and four beacons')],
 sl('pa-m','Particles',100,5000,100,2000)+sl('pa-r','Range noise σ',1,30,1,6)+'<button id="pa-play">Pause</button><button id="pa-kid">Kidnap the robot</button><button id="pa-new">Start over</button>',
 ro('Position error','pa-e')+ro('Effective guesses','pa-ess')+ro('Beacons on','pa-b'),
 ['Start with one beacon and watch the ring break up as the robot turns.','Two beacons leave a mirror-image ambiguity. When does it resolve?','Kidnap the robot. Only the few guesses that are re-scattered every step can find it again, so recovery takes a while with few particles.'],
 'Simon, Ch. 15. Setoodeh et al., Ch. 6','12_nonlinear_filters'))
intro=[('Two numbers that make a filter','The g-h filter: blending a prediction with a measurement','Labbe ch. 1'),
('Beliefs you can count','The discrete Bayes filter','Labbe ch. 2'),
('Bell curves instead of bar charts','Gaussians and the one-dimensional Kalman filter','Labbe ch. 3–4'),
('Hidden variables','Covariance, correlation and the full Kalman filter','Labbe ch. 5–6'),
('Designing a filter that survives real data','Tuning by likelihood, model order, outliers, sensor fusion','Labbe ch. 7–8')]
les=[('Random signals','AR processes, spectra, autocorrelation','Kay I App. 1; Kay II Ch. 2; Simon Ch. 2'),
('The Cramér-Rao bound','Fisher information, threshold effect, bias','Kay I Ch. 2–3, 5'),
('Linear models and least squares','BLUE, weighting, recursion, forgetting','Kay I Ch. 4, 6, 8; Simon Ch. 3'),
('Maximum likelihood and EM','Local maxima, moments, mixtures','Kay I Ch. 7, 9; Setoodeh Ch. 10'),
('Bayesian estimation and Wiener filters','Priors, MMSE and MAP, smoothing','Kay I Ch. 10–12; Simon §3.4'),
('Neyman-Pearson and matched filters','ROC, coloured noise, Bayes risk','Kay II Ch. 1, 3, 4'),
('Unknown signals','Energy detector, estimator-correlator, GLRT','Kay II Ch. 5–8'),
('Unknown noise','CFAR, heavy tails, change detection','Kay II Ch. 9, 10, 12'),
('The Kalman filter','Tuning, consistency, smoothing, EM','Kay I Ch. 13; Simon Ch. 5, 9; Wang & Guan Ch. 7'),
('Numerics','Square root, U-D, information, fading memory','Simon Ch. 6–7; Wang & Guan Ch. 8'),
('Wrong models','H∞, UFIR, SVSF, multiple models','Simon Ch. 10–11; Shmaliy & Zhao Ch. 4, 6, 8; Setoodeh Ch. 7'),
('Nonlinear filters','EKF, UKF, CKF, particles, posterior bound','Simon Ch. 13–15; Setoodeh Ch. 4–6'),
('Feedback','Observers, LQR, LQG, disturbance rejection','Wang & Guan Ch. 1, 3–5, 7'),
('Complex data and arrays','IQ tones, unknown phase, beamforming, MUSIC, adaptive detection','Kay I Ch. 15; Kay II Ch. 13'),
('Particle filters in depth','Importance sampling, resampling, proposal densities, auxiliary filter, MAP paths','Simon Ch. 15; Setoodeh Ch. 6; Arulampalam et al. 2002')]
files=sorted((R/'tutorials').glob('[0-9]*.py'))
first=[f for f in files if f.stem.startswith('00')]; rest=[f for f in files if not f.stem.startswith('00')]
assert len(first)==len(intro) and len(rest)==len(les), "update the tutorial lists in tools/build_index.py"
row=lambda n,f,a,b,c: f'<tr><td>{n}</td><td><a href="tutorials/{f.stem}.html">{html.escape(a)}</a><br><span style="font-weight:400;color:var(--soft)">{html.escape(b)}</span></td><td>{html.escape(c)}</td></tr>'
group=lambda t: f'<tr class="group"><td colspan="3">{t}</td></tr>'
rows=group('Start here: no background needed')+''.join(row(f'S{i+1}',f,*x) for i,(f,x) in enumerate(zip(first,intro)))
rows+=group('The full course')+''.join(row(i+1,f,*x) for i,(f,x) in enumerate(zip(rest,les)))
page=f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detection &amp; Estimation Lab</title>
<meta name="description" content="Interactive demos and Python tutorials on detection theory, estimation theory and Kalman, robust and nonlinear filtering.">
<link rel="stylesheet" href="css/site.css">
</head>
<body>
<header class="top"><a class="home" href="#">Detection &amp; Estimation Lab</a>
<nav><a href="#demos">Demos</a><a href="#tutorials">Tutorials</a><a href="#toolbox">Toolbox</a><a href="api.html">API</a></nav></header>
<main>
<h1>Is it signal, or is it noise?</h1>
<p class="lede">Eleven experiments to run in your browser, twenty tutorials, and the Python toolbox behind them.</p>
<p class="links" style="margin:-10px 0 34px">New to filtering? <a href="tutorials/00a_gh_filter.html">Start here</a><a href="#gh">Try the simplest filter</a><a href="#train">Find the train</a></p>
<div id="demos">
{chr(10).join(D)}
</div>
<section class="list" id="tutorials"><h2>Tutorials</h2>
<p>Each one is a script you can step through cell by cell in Spyder or VS Code, a Jupyter notebook, and a web page. They are written to be read next to the books, not instead of them.</p>
<table class="lessons"><tbody>{rows}</tbody></table></section>
<section class="list" id="toolbox"><h2>Toolbox</h2>
<p>The <code>delab</code> package needs only NumPy, SciPy and Matplotlib. Its tests check every algorithm against theory or against a second, independent way of getting the same answer. Every function is listed in the <a href="api.html">API reference</a>.</p>
<pre><code>pip install -e .

from delab import kalman, models
F, Q = models.constant_velocity(dt=1.0, q=0.02)
x, y = kalman.simulate(F, [[1, 0]], Q, [[25]], [0, 1], T=100, rng=0)
track = kalman.kf(y, F, [[1, 0]], Q, [[25]], x0=[0, 1], P0=[[100, 0], [0, 1]])</code></pre></section>
</main>
<footer><p>Independent study notes. The explanations, code and figures are original; the books cited are the property of their authors and publishers and are not reproduced here.</p></footer>
<script src="js/core.js"></script><script src="js/plot.js"></script><script src="js/demos.js"></script>
</body>
</html>
'''
(R/'docs/index.html').write_text(page,encoding='utf-8')
