/**
 * Omegle Health - Health Insurance Cost Prediction System
    * ML - powered insurance cost prediction with Python backend
        */

// API Config
const API_URL = 'http://localhost:5000';
let isLive = false;
let planCache = null;

// Check if backend is available
async function checkHealth() {
    try {
        const res = await fetch(`${API_URL}/api/health`, { signal: AbortSignal.timeout(2000) });
        const data = await res.json();
        isLive = data.status === 'ok' && data.model_loaded;
        if (isLive) {
            console.log('✅ ML Backend Online. R²:', data.metrics?.test_r2?.toFixed(3));
        }
    } catch (e) {
        isLive = false;
        console.warn('⚠️ Using local fallback pricing');
    }
}
checkHealth();

const qs = (sel) => document.querySelector(sel);
const qsa = (sel) => document.querySelectorAll(sel);
const $ = qs;
const $$ = qsa;

// Form data holder
const state = {
    currentStep: 0,
    purpose: '',
    pincode: '',
    location: '',
    mobile: '',
    fullName: '',
    email: '',
    gender: 'male',
    members: ['self'], // Selected member types
    counts: { son: 1, daughter: 1 }, // Counts for multiple members
    memberDetails: [], // { type, label, age, dob }
    conditions: ['none'],
    isSmoker: false,
    bmi: 24.2,
    annualIncome: '',
    sumInsured: 10,
    tenure: 1,
    planId: 0,
    authCode: ''
};

// Quick PIN lookups
const PIN_DB = {
    // Andhra Pradesh Major Cities
    "520001": "VIJAYAWADA, ANDHRA PRADESH",
    "520002": "VIJAYAWADA CITY, ANDHRA PRADESH",
    "520010": "VIJAYAWADA (BENZ CIRCLE), ANDHRA PRADESH",
    "530001": "VISAKHAPATNAM, ANDHRA PRADESH",
    "530003": "VISAKHAPATNAM (CITY), ANDHRA PRADESH",
    "530016": "VISAKHAPATNAM (MVP COLONY), ANDHRA PRADESH",
    "530017": "VISAKHAPATNAM (CITY), ANDHRA PRADESH",
    "530020": "VISAKHAPATNAM (GAJUWAKA), ANDHRA PRADESH",
    "530048": "VISAKHAPATNAM (MADHURAWADA), ANDHRA PRADESH",
    "522001": "GUNTUR CITY, ANDHRA PRADESH",
    "522002": "GUNTUR (OFFICE), ANDHRA PRADESH",
    "522007": "GUNTUR (CITY), ANDHRA PRADESH",
    "517501": "TIRUPATI CITY, ANDHRA PRADESH",
    "517507": "TIRUMALA, ANDHRA PRADESH",
    "524001": "NELLORE CITY, ANDHRA PRADESH",
    "524003": "NELLORE (OFFICE), ANDHRA PRADESH",
    "518001": "KURNOOL CITY, ANDHRA PRADESH",
    "518002": "KURNOOL (OFFICE), ANDHRA PRADESH",
    "533001": "KAKINADA CITY, ANDHRA PRADESH",
    "533101": "RAJAHMUNDRY CITY, ANDHRA PRADESH",
    "515001": "ANANTAPUR CITY, ANDHRA PRADESH",
    "516001": "KADAPA CITY, ANDHRA PRADESH",
    "535001": "VIZIANAGARAM CITY, ANDHRA PRADESH",
    "532001": "SRIKAKULAM CITY, ANDHRA PRADESH",
    "521001": "MACHILIPATNAM, ANDHRA PRADESH",
    "534001": "ELURU, ANDHRA PRADESH",
    "523001": "ONGOLE CITY, ANDHRA PRADESH",

    // Metro Cities
    '110001': 'NEW DELHI, DELHI',
    '400001': 'MUMBAI, MAHARASHTRA',
    '500001': 'HYDERABAD (CITY), TELANGANA',
    '500081': 'HITEC CITY, TELANGANA',
    '600001': 'CHENNAI, TAMIL NADU',
    '560001': 'BENGALURU, KARNATAKA',
    '700001': 'KOLKATA, WEST BENGAL',
    '302001': 'JAIPUR, RAJASTHAN',
    '380001': 'AHMEDABAD, GUJARAT',
    '411001': 'PUNE, MAHARASHTRA',
    '226001': 'LUCKNOW, UTTAR PRADESH',
    '122001': 'GURUGRAM, HARYANA',
    '201301': 'NOIDA, UTTAR PRADESH',
};

/**
 * Logic for calculating plan prices locally.
 */
class PricingEngine {
    constructor() {
        // Base rates per lakh of sum insured (annual, per member category)
        this.baseRates = {
            self: { child: 800, young: 1800, adult: 2800, middle: 4500, senior: 8500 },
            wife: { child: 800, young: 1700, adult: 2600, middle: 4200, senior: 8200 },
            husband: { child: 800, young: 1900, adult: 2900, middle: 4600, senior: 8600 },
            son: { child: 600, young: 1200, adult: 2200, middle: 3800, senior: 7500 },
            daughter: { child: 600, young: 1200, adult: 2200, middle: 3800, senior: 7500 },
            father: { child: 800, young: 2000, adult: 3200, middle: 5500, senior: 10500 },
            mother: { child: 800, young: 1900, adult: 3000, middle: 5200, senior: 10000 },
            fatherInLaw: { child: 800, young: 2000, adult: 3200, middle: 5500, senior: 10500 },
            motherInLaw: { child: 800, young: 1900, adult: 3000, middle: 5200, senior: 10000 },
        };

        // Condition multipliers
        this.conditionMultipliers = {
            diabetes: 1.25,
            hypertension: 1.20,
            thyroid: 1.10,
            asthma: 1.15,
            heart: 1.40,
            none: 1.0,
        };

        // BMI multipliers
        this.bmiMultipliers = [
            { range: [0, 18.5], mult: 1.10 },    // Underweight
            { range: [18.5, 25], mult: 1.00 },    // Normal
            { range: [25, 30], mult: 1.15 },       // Overweight
            { range: [30, 35], mult: 1.25 },       // Obese class 1
            { range: [35, 100], mult: 1.35 },      // Obese class 2+
        ];

        // Region multipliers based on metro tier
        this.regionMultipliers = {
            'DELHI': 1.15,
            'MAHARASHTRA': 1.12,
            'KARNATAKA': 1.10,
            'TELANGANA': 1.08,
            'TAMIL NADU': 1.08,
            'WEST BENGAL': 1.05,
            'KERALA': 1.06,
            'HARYANA': 1.10,
            'UTTAR PRADESH': 1.02,
            'RAJASTHAN': 1.00,
            'GUJARAT': 1.03,
            'ANDHRA PRADESH': 1.02,
            'PUNJAB': 1.04,
            'CHANDIGARH': 1.10,
            'BIHAR': 0.98,
            'ODISHA': 0.98,
            'JHARKHAND': 0.98,
            'MADHYA PRADESH': 1.00,
        };

        // Tenure discounts
        this.tenureDiscounts = {
            1: 1.0,
            2: 0.92,  // 8% off
            3: 0.85,  // 15% off
        };

        // Plan tiers
        this.planTiers = [
            {
                name: 'MediShield Essential',
                multiplier: 0.75,
                discount: 32,
                features: [
                    'Basic hospitalization cover',
                    'Annual Health Checkup',
                    'Consumables covered',
                    'Day care procedures',
                    'Ambulance charges',
                ],
                description: 'Comprehensive plan for essential coverage',
            },
            {
                name: 'MediShield Premier',
                multiplier: 1.0,
                discount: 27,
                recommended: true,
                features: [
                    'Comprehensive plan + Additional Riders',
                    'Health Checkup',
                    'Consumables covered',
                    '100% hospital bills paid* - No co-payment or room rent capping',
                    'Restoration benefit',
                    'AYUSH treatment covered',
                ],
                description: 'Comprehensive plan + Additional Riders',
            },
            {
                name: 'MediShield Premier Plus',
                multiplier: 1.3,
                discount: 25,
                features: [
                    '60L = 10L MediShield Premier + 50L MediShield Plus',
                    'Health Checkup',
                    'Consumables covered',
                    '100% hospital bills paid* - No co-payment or room rent capping',
                    'Global coverage',
                    'Air ambulance',
                    'Organ donor expenses',
                ],
                description: '60L coverage with super top-up',
            },
        ];
    }

    getAgeCategory(age) {
        if (age <= 17) return 'child';
        if (age <= 30) return 'young';
        if (age <= 45) return 'adult';
        if (age <= 60) return 'middle';
        return 'senior';
    }

    getRegionMultiplier(location) {
        if (!location) return 1.0;
        const state = location.split(',').pop()?.trim().toUpperCase() || '';
        return this.regionMultipliers[state] || 1.0;
    }

    getBmiMultiplier(bmi) {
        if (!bmi || bmi <= 0) return 1.0;
        for (const { range, mult } of this.bmiMultipliers) {
            if (bmi >= range[0] && bmi < range[1]) return mult;
        }
        return 1.0;
    }

    predict(state) {
        const { memberDetails, conditions, isSmoker, bmi, sumInsured, tenure, location } = state;

        // Calculate total base premium for all members
        let totalBase = 0;
        for (const member of memberDetails) {
            const category = this.getAgeCategory(member.age);
            const memberType = member.type || 'self';
            const rates = this.baseRates[memberType] || this.baseRates.self;
            const baseRate = rates[category] || 2500;
            totalBase += baseRate * sumInsured;
        }

        // Apply condition multipliers (compound)
        let conditionMult = 1.0;
        if (conditions.length > 0 && !conditions.includes('none')) {
            for (const cond of conditions) {
                conditionMult *= (this.conditionMultipliers[cond] || 1.0);
            }
        }

        // Smoker surcharge
        const smokerMult = isSmoker ? 1.20 : 1.0;

        // BMI multiplier
        const bmiMult = this.getBmiMultiplier(bmi);

        // Region multiplier
        const regionMult = this.getRegionMultiplier(location);

        // Family discount (more members = slight discount)
        const familyDiscount = memberDetails.length >= 4 ? 0.92 :
            memberDetails.length >= 3 ? 0.95 :
                memberDetails.length >= 2 ? 0.97 : 1.0;

        // Tenure discount
        const tenureDisc = this.tenureDiscounts[tenure] || 1.0;

        // Calculate final base premium
        const basePremium = totalBase * conditionMult * smokerMult * bmiMult * regionMult * familyDiscount * tenureDisc * tenure;

        // Generate plans
        const plans = this.planTiers.map(tier => {
            const premium = Math.round(basePremium * tier.multiplier);
            const originalPrice = Math.round(premium / (1 - tier.discount / 100));
            return {
                name: tier.name,
                premium,
                originalPrice,
                discount: tier.discount,
                features: tier.features,
                description: tier.description,
                recommended: tier.recommended || false,
            };
        });

        return plans;
    }
}

const calculator = new PricingEngine();


function initParticles() {
    const el = qs('#bgParticles');
    const pallete = ['#212121', '#424242', '#90e0ef', '#caf0f8', '#0077b6'];

    for (let i = 0; i < 22; i++) {
        const p = document.createElement('div');
        p.className = 'bg-particle';
        const size = Math.random() * 10 + 5;
        p.style.cssText = `
            width: ${size}px; height: ${size}px;
            background: ${pallete[Math.floor(Math.random() * pallete.length)]};
            left: ${Math.random() * 100}%;
            animation-duration: ${Math.random() * 10 + 15}s;
            animation-delay: ${Math.random() * 5}s;
        `;
        el.appendChild(p);
    }
}

// Multi-step core logic
function goToStep(step, reverse = false) {
    const prev = state.currentStep;
    state.currentStep = step;

    // View cleanup
    qsa('.step-card').forEach(c => c.classList.remove('active'));

    const activeCard = qs(`#step${step}`);
    if (activeCard) {
        activeCard.classList.add('active');
        activeCard.style.animation = reverse
            ? 'slideInReverse 0.45s cubic-bezier(0.34, 1.56, 0.64, 1)'
            : 'slideIn 0.45s cubic-bezier(0.34, 1.56, 0.64, 1)';
    }

    renderProgress(step);
    setLabel(step);

    // Contextual UI toggles
    const isSpecialStep = [0, 7, 8].includes(step);
    qs('#progressContainer').style.display = isSpecialStep ? 'none' : '';
    qs('#promoBanner').style.display = isSpecialStep ? 'none' : '';
    qs('#disclaimer').style.display = isSpecialStep ? 'none' : '';

    // Auto-hide header on final page
    qs('#appHeader').style.display = (step === 8) ? 'none' : '';

    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function renderProgress(step) {
    const s = Math.min(step, 6);
    qs('#progressFill').style.width = `${(s / 6) * 100}%`;

    qsa('.progress-step').forEach((el, i) => {
        const index = i + 1;
        el.classList.remove('active', 'completed');
        if (index < s) el.classList.add('completed');
        if (index === s) el.classList.add('active');
    });
}

function setLabel(step) {
    const msgs = {
        0: "Hi! I'm Maya😊, your advisor. Let's find your plan!",
        1: "What's the plan for today?",
        2: "Where are you located? (Helps with local pricing)",
        3: "Who is this policy for?",
        4: "We'll send the quote to your phone.",
        5: "Who all are we covering?",
        6: "Almost done! Just a few more details.",
        7: "Your custom quotes are ready! 🎉",
        8: "Thanks! We'll be in touch soon. 😊",
    };
    qs('#headerSubtitle').textContent = msgs[step] || msgs[0];
}

// Button bindings
qs('#startExploringBtn').onclick = () => goToStep(1);

qsa('.purpose-card').forEach(card => {
    card.onclick = () => {
        state.purpose = card.dataset.purpose;
        card.style.transform = 'scale(0.96)';
        setTimeout(() => {
            card.style.transform = '';
            goToStep(2);
        }, 120);
    };
});

const pinInput = qs('#pincode');
const locBox = qs('#locationDisplay');
const pinIcon = qs('#pincodeStatus');

pinInput.oninput = (e) => {
    let val = e.target.value.replace(/\D/g, '');
    e.target.value = val;

    if (val.length === 6) {
        const match = PIN_DB[val];
        if (match) {
            state.pincode = val;
            state.location = match;
            locBox.textContent = match;
            locBox.style.color = '#45b7af';
            pinInput.classList.add('valid');
            pinInput.classList.remove('invalid');
            pinIcon.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="10" fill="#45b7af"/><polyline points="8 12 11 15 16 9" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>';
            pinIcon.classList.add('show');
        } else {
            const guess = guessState(val);
            if (guess) {
                state.pincode = val;
                state.location = guess;
                locBox.textContent = guess;
                locBox.style.color = '#45b7af';
                pinInput.classList.add('valid');
                pinInput.classList.remove('invalid');
                pinIcon.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="10" fill="#45b7af"/><polyline points="8 12 11 15 16 9" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>';
                pinIcon.classList.add('show');
            } else {
                locBox.textContent = 'Unknown PIN Code';
                locBox.style.color = '#ff6b6b';
                pinInput.classList.add('invalid');
                pinInput.classList.remove('valid');
                pinIcon.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="10" fill="#ff6b6b"/><line x1="15" y1="9" x2="9" y2="15" stroke="white" stroke-width="2.5" stroke-linecap="round"/><line x1="9" y1="9" x2="15" y2="15" stroke="white" stroke-width="2.5" stroke-linecap="round"/></svg>';
                pinIcon.classList.add('show');
                state.location = '';
            }
        }
    } else {
        locBox.textContent = '';
        pinInput.classList.remove('valid', 'invalid');
        pinIcon.classList.remove('show');
        state.location = '';
    }
};

function guessState(pin) {
    const p2 = parseInt(pin.substring(0, 2));
    const p3 = parseInt(pin.substring(0, 3));

    if (p2 < 11 || p2 > 85) return null;

    if ([50, 51, 52, 53].includes(p2)) {
        if ([530, 531].includes(p3)) return 'VISAKHAPATNAM, AP';
        if (p3 === 532) return 'SRIKAKULAM, AP';
        if (p3 === 533) return 'EAST GODAVARI, AP';
        if (p3 === 534) return 'WEST GODAVARI, AP';
        if (p3 === 535) return 'VIZIANAGARAM, AP';
        if ([520, 521].includes(p3)) return 'KRISHNA, AP';
        if (p3 === 522) return 'GUNTUR, AP';
        if (p3 === 523) return 'PRAKASAM, AP';
        if (p3 === 524) return 'NELLORE, AP';
        if (p3 === 515) return 'ANANTAPUR, AP';
        if (p3 === 516) return 'KADAPA, AP';
        if (p3 === 517) return 'CHITTOOR, AP';
        if (p3 === 518) return 'KURNOOL, AP';
        return p2 === 50 ? 'HYDERABAD, TS' : 'ANDHRA PRADESH';
    }

    if (p2 === 11) return 'DELHI';
    if (p2 >= 12 && p2 <= 13) return 'HARYANA';
    if (p2 >= 14 && p2 <= 15) return 'PUNJAB';
    if (p2 === 16) return 'CHANDIGARH';
    if (p2 === 17) return 'HIMACHAL';
    if (p2 >= 18 && p2 <= 19) return 'J&K';
    if (p2 >= 20 && p2 <= 28) return 'UP';
    if (p2 >= 30 && p2 <= 34) return 'RAJASTHAN';
    if (p2 >= 36 && p2 <= 39) return 'GUJARAT';
    if (p2 >= 40 && p2 <= 44) return 'MAHARASHTRA';
    if (p2 >= 45 && p2 <= 49) return 'MP';
    if (p2 >= 56 && p2 <= 59) return 'KARNATAKA';
    if (p2 >= 60 && p2 <= 64) return 'TAMIL NADU';
    if (p2 >= 67 && p2 <= 69) return 'KERALA';
    if (p2 >= 70 && p2 <= 74) return 'WEST BENGAL';
    if (p2 >= 75 && p2 <= 77) return 'ODISHA';
    if (p2 >= 78 && p2 <= 79) return 'ASSAM';
    if (p2 >= 80 && p2 <= 85) return 'BIHAR';
    return null;
}

// Basic field binding
qs('#fullName').oninput = (e) => state.fullName = e.target.value;
qs('#email').oninput = (e) => state.email = e.target.value;
qs('#annualIncome').oninput = (e) => {
    e.target.value = e.target.value.replace(/\D/g, '');
    state.annualIncome = e.target.value;
};

// Next buttons
qs('#step2Next').onclick = () => {
    if (!state.pincode || state.pincode.length < 6 || !state.location) {
        if (!state.location && state.pincode.length === 6) {
            showToast('PIN code lookups failed. Try another?');
        } else {
            pinInput.classList.add('invalid');
            pinInput.focus();
            showToast('6 digits are required.');
        }
        return;
    }
    goToStep(3);
};

qs('#step3Next').onclick = () => {
    if (!state.fullName || state.fullName.trim().length < 2) {
        qs('#fullName').focus();
        return showToast('Full name needed');
    }
    if (!state.email || !state.email.includes('@')) {
        qs('#email').focus();
        return showToast('Valid email please');
    }
    if (!state.annualIncome || parseInt(state.annualIncome) <= 0) {
        qs('#annualIncome').focus();
        return showToast('Income is required for accuracy');
    }
    goToStep(4);
};

qs('#mobile').oninput = (e) => {
    e.target.value = e.target.value.replace(/\D/g, '');
    state.mobile = e.target.value;
};

// Send and Verify OTP
qs('#step4Next').onclick = async () => {
    if (!state.mobile || state.mobile.length < 10) {
        qs('#mobile').focus();
        return showToast('Mobile number looks short');
    }

    const nextBtn = qs('#step4Next');
    const oldText = nextBtn.innerHTML;
    nextBtn.disabled = true;
    nextBtn.innerHTML = 'Sending... <div class="btn-loader"></div>';

    try {
        const res = await fetch(`${API_URL}/api/send-otp`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mobile: state.mobile })
        });
        const data = await res.json();

        if (data.success) {
            state.authCode = data.otp_debug;

            qs('#mobileSection').style.display = 'none';
            qs('#otpSection').style.display = 'block';
            qs('#step4Next').style.display = 'none';
            qs('#verifyOtpBtn').style.display = 'flex';

            qs('#otpPhoneDisplay').textContent = `+91 ${state.mobile}`;
            qs('#headerSubtitle').textContent = "Confirm the code sent to your device";
            startOtpTimer();

            setTimeout(() => {
                alert(`[MediShield] Your code is: ${state.authCode}`);
            }, 600);
        } else {
            showToast(data.message || 'OTP send failed');
        }
    } catch (err) {
        showToast('Network error, try again?');
    } finally {
        nextBtn.disabled = false;
        nextBtn.innerHTML = oldText;
    }
};

// Back from Step 4
qs('#backBtn4').onclick = () => {
    if (qs('#otpSection').style.display === 'block') {
        qs('#otpSection').style.display = 'none';
        qs('#mobileSection').style.display = 'block';
        qs('#verifyOtpBtn').style.display = 'none';
        qs('#step4Next').style.display = 'flex';
        qs('#headerSubtitle').textContent = "Enter your mobile to get a quote.";
        clearInterval(otpTimerInterval);
    } else {
        goToStep(3, true);
    }
};

// OTP Logic
const otpFields = $$('.otp-field');

async function verifyOtp() {
    const enteredOtp = Array.from(otpFields).map(f => f.value).join('');

    if (enteredOtp.length < 4) return;

    // Update button state
    const btn = $('#verifyOtpBtn');
    const originalContent = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = 'Verifying... <div class="btn-loader"></div>';

    try {
        const response = await fetch(`${API_URL}/api/verify-otp`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                mobile: state.mobile,
                otp: enteredOtp
            })
        });

        const result = await response.json();

        if (result.success) {
            showToast('Verification Successful! ✅');

            setTimeout(() => {
                btn.innerHTML = originalContent;
                btn.disabled = false;
                otpFields.forEach(f => f.value = '');
                goToStep(5);
            }, 500);
        } else {
            showToast('Invalid Security Code! Please try again. ❌');
            btn.innerHTML = originalContent;
            btn.disabled = false;
            // Clear fields so they can retry
            otpFields.forEach(f => f.value = '');
            otpFields[0].focus();
        }
    } catch (err) {
        showToast('Verification failed. Please try again.');
        btn.disabled = false;
        btn.innerHTML = originalContent;
    }
}

otpFields.forEach((field, index) => {
    field.addEventListener('input', (e) => {
        const val = e.target.value;
        // Only allow numbers
        e.target.value = val.replace(/\D/g, '');

        if (e.target.value.length === 1) {
            if (index < otpFields.length - 1) {
                otpFields[index + 1].focus();
            } else {
                // All digits entered - auto verify
                verifyOtp();
            }
        }
    });

    field.addEventListener('keydown', (e) => {
        if (e.key === 'Backspace' && !field.value && index > 0) {
            otpFields[index - 1].focus();
        }
    });
});

let otpTimerInterval;
function startOtpTimer() {
    let timeLeft = 25;
    const btn = $('#resendOtp');
    btn.disabled = true;

    clearInterval(otpTimerInterval);
    otpTimerInterval = setInterval(() => {
        timeLeft--;
        if (timeLeft <= 0) {
            clearInterval(otpTimerInterval);
            btn.innerHTML = 'Resend OTP';
            btn.disabled = false;
        } else {
            btn.innerHTML = `Resend OTP in <span>${timeLeft}s</span>`;
        }
    }, 1000);
}

$('#resendOtp').addEventListener('click', async () => {
    const btn = $('#resendOtp');
    btn.disabled = true;
    btn.innerHTML = 'Sending...';

    try {
        const response = await fetch(`${API_URL}/api/send-otp`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mobile: state.mobile })
        });

        const result = await response.json();

        if (result.success) {
            state.authCode = result.otp_debug;
            otpFields.forEach(f => f.value = '');
            otpFields[0].focus();
            showToast('New code sent! 📨');
            startOtpTimer();

            setTimeout(() => {
                alert(`🔒 Omegle Health Security\n\nYour NEW code is: ${state.authCode}`);
            }, 500);
        }
    } catch (err) {
        showToast('Failed to resend. Check connection.');
    } finally {
        btn.disabled = false;
        btn.innerHTML = 'Resend OTP';
    }
});

$('#verifyOtpBtn').addEventListener('click', () => {
    const otp = Array.from(otpFields).map(f => f.value).join('');
    if (otp.length < 4) {
        showToast('Please enter the 4-digit code');
        return;
    }
    verifyOtp();
});

// ============================================
// Step 3: Member Selection
// ============================================
// Gender toggle
$$('.gender-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        $$('.gender-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state.gender = btn.dataset.gender;

        // Update spouse label
        const wifeLabel = $('#memberWife').nextElementSibling;
        if (state.gender === 'female') {
            wifeLabel.textContent = 'Husband';
        } else {
            wifeLabel.textContent = 'Wife';
        }
    });
});

// Member card selection
$$('.member-card').forEach(card => {
    card.addEventListener('click', (e) => {
        // Don't toggle if clicking count buttons
        if (e.target.closest('.count-btn')) return;

        const member = card.dataset.member;
        card.classList.toggle('selected');

        if (card.classList.contains('selected')) {
            if (!state.members.includes(member)) {
                state.members.push(member);
            }
            // Show count for son/daughter
            if (member === 'son') {
                $('#sonCount').style.display = 'flex';
            }
            if (member === 'daughter') {
                $('#daughterCount').style.display = 'flex';
            }
        } else {
            state.members = state.members.filter(m => m !== member);
            if (member === 'son') {
                $('#sonCount').style.display = 'none';
                state.counts.son = 1;
                $('#sonValue').textContent = '1';
            }
            if (member === 'daughter') {
                $('#daughterCount').style.display = 'none';
                state.counts.daughter = 1;
                $('#daughterValue').textContent = '1';
            }
        }
    });
});

// Son/Daughter count
$('#sonPlus').addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.counts.son < 4) {
        state.counts.son++;
        $('#sonValue').textContent = state.counts.son;
    }
});

$('#sonMinus').addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.counts.son > 1) {
        state.counts.son--;
        $('#sonValue').textContent = state.counts.son;
    }
});

$('#daughterPlus').addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.counts.daughter < 4) {
        state.counts.daughter++;
        $('#daughterValue').textContent = state.counts.daughter;
    }
});

$('#daughterMinus').addEventListener('click', (e) => {
    e.stopPropagation();
    if (state.counts.daughter > 1) {
        state.counts.daughter--;
        $('#daughterValue').textContent = state.counts.daughter;
    }
});

// View more members
$('#viewMoreBtn').addEventListener('click', () => {
    const extra = $('#extraMembers');
    const btn = $('#viewMoreBtn');
    if (extra.style.display === 'none') {
        extra.style.display = 'block';
        btn.innerHTML = 'View less members <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="18 15 12 9 6 15"/></svg>';
    } else {
        extra.style.display = 'none';
        btn.innerHTML = 'View more members <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="6 9 12 15 18 9"/></svg>';
    }
});

// Step 5 Next (Members)
qs('#step5Next').onclick = () => {
    if (state.members.length === 0) {
        return showToast('Select at least one member');
    }
    setupAges();
    goToStep(6);
};

// Setup DOB inputs for chosen members
function setupAges() {
    const box = qs('#ageEntries');
    box.innerHTML = '';
    state.memberDetails = [];

    const labels = {
        self: 'Self',
        wife: state.gender === 'female' ? 'Husband' : 'Wife',
        husband: 'Husband',
        son: 'Son',
        daughter: 'Daughter',
        father: 'Father',
        mother: 'Mother',
        fatherInLaw: 'Father-in-law',
        motherInLaw: 'Mother-in-law',
    };

    const list = [];
    state.members.forEach(m => {
        if (m === 'son') {
            for (let i = 0; i < state.counts.son; i++) {
                list.push({ type: 'son', label: state.counts.son > 1 ? `Son ${i + 1}` : 'Son' });
            }
        } else if (m === 'daughter') {
            for (let i = 0; i < state.counts.daughter; i++) {
                list.push({ type: 'daughter', label: state.counts.daughter > 1 ? `Daughter ${i + 1}` : 'Daughter' });
            }
        } else {
            list.push({ type: m, label: labels[m] || m });
        }
    });

    list.forEach((m, i) => {
        const row = document.createElement('div');
        row.className = 'age-entry';
        row.innerHTML = `
            <div class="age-avatar">
                <span class="age-avatar-badge">${m.label[0]}</span>
                <span class="age-avatar-label">${m.label}</span>
            </div>
            <div class="age-details">
                <input type="date" class="age-dob-input" id="dob_${i}">
                <div class="age-display" id="ageDisplay_${i}"></div>
            </div>
        `;
        box.appendChild(row);

        state.memberDetails.push({ type: m.type, label: m.label, dob: '', age: 0 });

        // Date cruncher
        row.querySelector('input').onchange = (e) => {
            const birth = new Date(e.target.value);
            const now = new Date();
            let yrs = now.getFullYear() - birth.getFullYear();
            if (now.getMonth() < birth.getMonth() || (now.getMonth() === birth.getMonth() && now.getDate() < birth.getDate())) {
                yrs--;
            }

            if (yrs >= 0 && yrs < 120) {
                state.memberDetails[i].dob = e.target.value;
                state.memberDetails[i].age = yrs;
                qs(`#ageDisplay_${i}`).textContent = `Age: ${yrs} Yrs`;
            }
        };
    });
}

// Add Member button in Step 6
$('#addMemberBtn').addEventListener('click', () => {
    goToStep(5, true);
});

// Health checks
qsa('.condition-chip input').forEach(input => {
    input.onchange = () => {
        if (input.value === 'none' && input.checked) {
            qsa('.condition-chip input').forEach(i => {
                if (i.value !== 'none') i.checked = false;
            });
            state.conditions = ['none'];
        } else {
            qs('#condNoneInput').checked = false;
            state.conditions = Array.from(qsa('.condition-chip input:checked')).map(i => i.value);
        }
    };
});

qs('#smokerInput').onchange = (e) => state.isSmoker = e.target.checked;

// BMI
$('#bmiValue').addEventListener('input', (e) => {
    state.bmi = parseFloat(e.target.value) || null;
});

// ============================================
// API Request Builder
// ============================================
function buildApiPayload() {
    return {
        fullName: state.fullName,
        mobile: state.mobile,
        email: state.email,
        members: state.memberDetails.map(m => ({
            type: m.type,
            age: m.age,
            label: m.label,
        })),
        conditions: state.conditions.filter(c => c !== 'none'),
        smoker: state.isSmoker,
        bmi: state.bmi || 24.0,
        annualIncome: state.annualIncome,
        sum_insured: state.sumInsured,
        tenure: state.tenure,
        pincode: state.pincode,
        gender: state.gender,
        num_children: state.memberDetails.filter(m => m.type === 'son' || m.type === 'daughter').length,
    };
}

// ============================================
// View Plans - Prediction (calls ML backend)
// ============================================
qs('#viewPlansBtn').onclick = async () => {
    // Check if everyone has a DOB
    if (state.memberDetails.some(m => !m.dob || m.age <= 0)) {
        return showToast('Set DOB for everyone first');
    }

    showLoader();

    try {
        if (isLive) {
            const payload = {
                fullName: state.fullName,
                mobile: state.mobile,
                email: state.email,
                members: state.memberDetails.map(m => ({ type: m.type, age: m.age, label: m.label })),
                conditions: state.conditions.filter(c => c !== 'none'),
                smoker: state.isSmoker,
                bmi: state.bmi || 24,
                annualIncome: state.annualIncome,
                sum_insured: state.sumInsured,
                tenure: state.tenure,
                pincode: state.pincode,
                gender: state.gender,
                num_children: state.memberDetails.filter(m => ['son', 'daughter'].includes(m.type)).length,
            };

            const res = await fetch(`${API_URL}/api/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const out = await res.json();

            if (out.success) {
                hideLoader();
                planCache = out.plans;
                renderResults(out.plans, out.prediction_details);
                goToStep(7);
                fireConfetti();
                return;
            }
        }

        // Local Calc Fallback
        console.log('Falling back to local calc...');
        setTimeout(() => {
            hideLoader();
            const plans = calculator.predict(state).map(p => ({
                ...p,
                original_price: p.originalPrice,
                gst_amount: Math.round(p.premium * 0.18),
                total_with_gst: Math.round(p.premium * 1.18),
            }));
            renderResults(plans, null);
            goToStep(7);
            fireConfetti();
        }, 1200);

    } catch (err) {
        console.error('Logic fail:', err);
        hideLoader();
    }
};



function showLoader() {
    const el = document.createElement('div');
    el.className = 'loading-overlay';
    el.id = 'loadingOverlay';
    el.innerHTML = `
        <div class="loading-spinner"></div>
        <div class="loading-text">${isLive ? '🧠 AI Model is analyzing your profile...' : 'Checking best plans for you...'}</div>
        <div class="loading-subtext">${isLive ? 'XGBoost ML processing 25+ factors' : 'Comparing 100+ local policies'}</div>
    `;
    document.body.appendChild(el);
}

function hideLoader() {
    const el = qs('#loadingOverlay');
    if (el) el.remove();
}

// ============================================
// Results Generation
// ============================================
// Core result rendering
function renderResults(plans, stats) {
    const names = state.memberDetails.map(m => m.label);
    let title = names.slice(0, 2).join(', ');
    if (names.length > 2) title += ` +${names.length - 2}`;
    if (state.pincode) title += ` — ${state.pincode}`;

    qs('#policyMembers').textContent = title;

    if (stats) renderAiBadge(stats);

    renderPlanGrid(plans);
    renderTable(plans);

    if (stats?.risk_factors) renderRisks(stats.risk_factors);
}

function renderAiBadge(det) {
    const old = document.getElementById('mlBadge');
    if (old) old.remove();

    const div = document.createElement('div');
    div.id = 'mlBadge';
    div.className = 'ml-badge';
    div.innerHTML = `
        <span class="ml-badge-icon">🧠</span>
        <span class="ml-badge-text"><strong>AI Analysis:</strong> XGBoost checked ${det.total_members} members, BMI ${det.bmi}</span>
    `;
    qs('#policyInfo')?.after(div);
}

function renderRisks(factors) {
    const old = document.getElementById('riskFactors');
    if (old) old.remove();

    if (!factors?.length) return;

    const box = document.createElement('div');
    box.id = 'riskFactors';
    box.className = 'risk-factors-container';

    const colors = { very_high: '#dc2626', high: '#ef4444', medium: '#f97316', positive: '#14b8a6' };

    box.innerHTML = `
        <h4 class="risk-analysis-title">📋 Health Analysis</h4>
        <div class="risk-factors-list">
            ${factors.map(f => `
                <div class="risk-factor-item">
                    <span class="risk-dot" style="background:${colors[f.impact] || '#94a3b8'};"></span>
                    <strong>${f.factor}</strong><span> — ${f.description}</span>
                </div>
            `).join('')}
        </div>
    `;
    qs('#featuresTable')?.before(box);
}

function renderPlanGrid(plans) {
    const box = qs('#plansContainer');
    box.innerHTML = '';

    // skip the 'essential' entry (plans[0]), show the top ones
    const activePlans = plans.slice(1);

    activePlans.forEach((p, i) => {
        const card = document.createElement('div');
        card.className = 'plan-card';
        if (i === 0) {
            card.classList.add('selected', 'recommended');
            state.planId = i;
        }
        card.dataset.idx = i;

        const base = p.original_price || p.originalPrice || 0;
        const tax = p.gst_amount || Math.round(p.premium * 0.18);

        card.innerHTML = `
            ${p.recommended ? '<div class="recommended-badge">Recommended</div>' : ''}
            <div class="plan-radio"></div>
            <h3 class="plan-name">${p.name}</h3>
            <div class="plan-discount">${p.discount}% Off</div>
            <div class="plan-original-price">₹${base.toLocaleString('en-IN')}</div>
            <div class="plan-price"><span class="currency">₹</span>${p.premium.toLocaleString('en-IN')}</div>
            <div class="plan-gst">+ GST ₹${tax.toLocaleString('en-IN')}</div>
        `;

        card.onclick = () => {
            qsa('.plan-card').forEach(c => c.classList.remove('selected'));
            card.classList.add('selected');
            state.planId = i;
        };

        box.appendChild(card);
    });
}

function renderTable(plans) {
    const box = qs('#featuresTable');
    box.innerHTML = '';

    const list = plans.slice(1);
    const rows = [
        { title: 'Type', vals: list.map(p => p.description) },
        { title: 'Checkups', vals: ['Included', 'Included'] },
        { title: 'Consumables', vals: ['Covered', 'Covered'] },
        { title: 'Room Limits', vals: ['No Capping', 'No Capping'] },
    ];

    rows.forEach(r => {
        const div = document.createElement('div');
        div.className = 'feature-row';
        div.innerHTML = r.vals.map((v, i) => `
            <div class="feature-cell ${i === 0 ? 'highlight' : ''}">${v}</div>
        `).join('');
        box.appendChild(div);
    });

    const actionRow = document.createElement('div');
    actionRow.className = 'feature-row';
    actionRow.innerHTML = list.map((p, i) => `
        <div class="feature-cell">
            <button class="view-benefits-btn" data-id="${i}">Full Benefits →</button>
        </div>
    `).join('');
    box.appendChild(actionRow);

    actionRow.querySelectorAll('button').forEach(btn => {
        btn.onclick = () => showModal(list[parseInt(btn.dataset.id)]);
    });
}

// ============================================
// Benefits Modal
// ============================================
function showModal(plan) {
    const perks = [
        { icon: '🏥', h: 'Hospitalization', d: `Covered up to ₹${state.sumInsured}L` },
        { icon: '🔬', h: 'Pre/Post Hospital', d: '60 days pre & 180 days post coverage' },
        { icon: '💊', h: 'Consumables', d: 'Gloves, kits, etc. included' },
        { icon: '🏠', h: 'No Room Rent Capping', d: 'Choose any room without limits' },
        { icon: '🚑', h: 'Ambulance', d: 'Up to ₹5,000 covered' },
        { icon: '🔄', h: 'Restoration', d: '100% reload once a year' },
    ];

    const el = document.createElement('div');
    el.className = 'modal-overlay';
    el.innerHTML = `
        <div class="modal-content">
            <div class="modal-header">
                <h2 class="modal-title">${plan.name}</h2>
                <button class="modal-close" id="closeX">✕</button>
            </div>
            ${perks.map(p => `
                <div class="benefit-item">
                    <div class="benefit-icon">${p.icon}</div>
                    <div class="benefit-text">
                        <h4>${p.h}</h4>
                        <p>${p.d}</p>
                    </div>
                </div>
            `).join('')}
        </div>
    `;

    document.body.appendChild(el);
    qs('#closeX').onclick = () => el.remove();
    el.onclick = (e) => { if (e.target === el) el.remove(); };
}

// ============================================
// Confetti Effect
// ============================================
function fireConfetti() {
    const box = qs('#confettiContainer');
    if (!box) return;
    box.innerHTML = '';

    const colors = ['#0E1B48', '#C18DB4', '#E2CAD8', '#87A7D0', '#ff6b6b', '#4ecdc4'];

    for (let i = 0; i < 35; i++) {
        const p = document.createElement('div');
        p.className = 'confetti-piece';
        const color = colors[Math.floor(Math.random() * colors.length)];
        const size = Math.random() * 8 + 4;

        p.style.cssText = `
            left: ${Math.random() * 100}%;
            top: ${Math.random() * 40}%;
            width: ${size}px;
            height: ${size * 0.7}px;
            background: ${color};
            animation-delay: ${Math.random() * 0.5}s;
            animation-duration: ${Math.random() * 1.5 + 1.2}s;
        `;
        box.appendChild(p);
    }
}

// ============================================
// Plan Controls
// ============================================
// Tenure buttons
$$('.tenure-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        $$('.tenure-btn').forEach(b => {
            b.classList.remove('active');
            b.innerHTML = b.dataset.tenure + (btn.dataset.tenure === '1' ? ' yr' : ' yrs');
        });
        btn.classList.add('active');
        btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg> ${btn.dataset.tenure} ${btn.dataset.tenure === '1' ? 'yr' : 'yrs'}`;

        state.tenure = parseInt(btn.dataset.tenure);
        recalc();
    });
});

// Find right value button
// Plan adjustments
qsa('.tenure-btn').forEach(btn => {
    btn.onclick = () => {
        qsa('.tenure-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state.tenure = parseInt(btn.dataset.tenure);
        recalc();
    };
});

qs('#findValueBtn').onclick = () => {
    const s = qs('#sumSliderContainer');
    s.style.display = (s.style.display === 'none') ? 'block' : 'none';
};

qs('#sumSlider').oninput = (e) => {
    state.sumInsured = parseInt(e.target.value);
    qs('#sumAmount').textContent = state.sumInsured;
    recalc();
};

async function recalc() {
    try {
        if (isLive) {
            const res = await fetch(`${API_URL}/api/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ...state, sum_insured: state.sumInsured, tenure: state.tenure })
            });
            const out = await res.json();
            if (out.success) {
                planCache = out.plans;
                renderPlanGrid(out.plans);
                renderTable(out.plans);
                return;
            }
        }
    } catch (err) { console.warn('Recalc error'); }

    // Fallback
    const plans = calculator.predict(state).map(p => ({
        ...p,
        original_price: p.originalPrice,
        gst_amount: Math.round(p.premium * 0.18),
        total_with_gst: Math.round(p.premium * 1.18),
    }));
    renderPlanGrid(plans);
    renderTable(plans);
}

// ============================================
// Back Navigation
// ============================================
// Navigation helpers
qs('#backBtn1').onclick = () => goToStep(0, true);
qs('#backBtn2').onclick = () => goToStep(1, true);
qs('#backBtn3').onclick = () => goToStep(2, true);
qs('#backBtn4').onclick = () => goToStep(3, true);
qs('#backBtn5').onclick = () => goToStep(4, true);
qs('#backBtn6').onclick = () => goToStep(5, true);

qs('#bannerClose').onclick = () => qs('#successBanner').style.display = 'none';
qs('#editPolicyBtn').onclick = () => goToStep(5, true);
qs('#startOverBtn').onclick = () => location.reload();

// Start over


function saveQuote() {
    const plans = calculator.predict(state).slice(1);
    const choice = plans[state.planId] || plans[0];

    const data = {
        name: state.fullName || 'Guest',
        members: state.memberDetails.map(m => `${m.label} (${m.age})`).join(', '),
        plan: choice.name,
        cost: `₹${choice.premium.toLocaleString('en-IN')}`,
        sum: `${state.sumInsured} Lacs`,
        tenure: `${state.tenure} Year(s)`,
        place: state.location,
        day: new Date().toLocaleDateString('en-IN')
    };

    const doc = `
--------------------------------------------------
    MEDISHIELD PRO - OFFICIAL QUOTE
--------------------------------------------------
Date: ${data.day}
Ref: MSP-${Date.now().toString().slice(-6)}

CUSTOMER:
Name: ${data.name}
Location: ${data.place}
Members: ${data.members}

POLICY SUMMARY:
Plan: ${data.plan}
Sum Insured: ${data.sum}
Duration: ${data.tenure}
Annual Premium: ${data.cost} (Excl. GST)

* Indicative quote based on provided info.
--------------------------------------------------
    `.trim();

    const blob = new Blob([doc], { type: 'text/plain' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `Quote_${Date.now()}.txt`;
    link.click();
    showToast('Quote saved to downloads');
}

qs('#downloadQuoteBtn').onclick = saveQuote;

// ============================================
// Toast Notification
// ============================================
function showToast(message) {
    const toast = $('#toast');
    $('#toastMessage').textContent = message;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 3000);
}

// ============================================
// Initialize
// ============================================
// ============================================
// Initialize
// ============================================
document.addEventListener('DOMContentLoaded', () => {
    initParticles();
    initTheme();
    initBmi();
    goToStep(0);
});

// Theme Logic
function initTheme() {
    const themeToggle = document.getElementById('themeToggle');
    const savedTheme = localStorage.getItem('theme') || 'light';

    document.documentElement.setAttribute('data-theme', savedTheme);

    themeToggle.addEventListener('click', () => {
        const currentTheme = document.documentElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'light' ? 'dark' : 'light';

        document.documentElement.setAttribute('data-theme', newTheme);
        localStorage.setItem('theme', newTheme);

        // Add a nice ripple or sparkle effect? Let's just toast for now
        showToast(`Switched to ${newTheme} mode`);
    });
}

// BMI Tool Logic
function initBmi() {
    const hIn = qs('#bmiHeight');
    const wIn = qs('#bmiWeight');
    const badge = qs('#bmiResult');

    function calc() {
        const h = parseFloat(hIn.value) / 100;
        const w = parseFloat(wIn.value);

        if (h > 0 && w > 0) {
            const bmi = (w / (h * h)).toFixed(1);
            badge.textContent = bmi;
            state.bmi = parseFloat(bmi);

            if (bmi < 18.5) badge.style.background = '#87A7D0';
            else if (bmi < 25) badge.style.background = '#45b7af';
            else if (bmi < 30) badge.style.background = '#C18DB4';
            else badge.style.background = '#27425D';
        }
    }

    hIn.oninput = calc;
    wIn.oninput = calc;
}

// Final Page
qs('#finishBtn').onclick = () => {
    goToStep(8);
    setTimeout(fireConfetti, 400);
};

qs('#thankYouHomeBtn').onclick = () => location.reload();
