import ButtonSm from '@/components/ui-components/ButtonSm';
import SettingRow from '@/components/common/settings-layout/setting-row';
import SettingsGroupHeading from '@/components/common/settings-layout/settings-group-heading';
import SettingToggleSwitch from '@/components/common/settings-layout/setting-toggle-switch';
import {useAppDispatch, useAppSelector} from '@/store/hooks';
import {
    type ColorMarkerConfig,
    mocapColorMarkerAdded,
    mocapColorMarkerRemoved,
    mocapColorMarkerUpdated,
    mocapColorTrackingChanged,
} from '@/store/slices/mocap';

const COLOR_GROUP_INFO = {
    title: 'Colour tracking',
    text: <>
        <p>The legacy colour tracker finds the largest round blob of each configured colour
            in every camera frame and triangulates those 2D points like skeleton keypoints.</p>
        <p><em>Markers do not need a skeleton model; they appear as separate 3D points in the
            recording Parquet and in the Blender scene.</em></p>
    </>,
};

const COLOR_TOGGLE_INFO = {
    title: 'Detect colour markers',
    text: <p>Runs colour detection beside the skeleton detector. Pose tracking stays enabled
        because body alignment still needs the skeleton.</p>,
};

const COLOR_MARKER_INFO = {
    title: 'Colour marker',
    text: <p>Pick the marker colour and give it a unique name. Tolerances widen the HSV window
        around the picked colour; circularity and solidity reject irregular blobs.</p>,
};

function toHex(rgb: [number, number, number]): string {
    return `#${rgb.map(channel => channel.toString(16).padStart(2, '0')).join('')}`;
}

function fromHex(hex: string): [number, number, number] {
    return [
        parseInt(hex.slice(1, 3), 16),
        parseInt(hex.slice(3, 5), 16),
        parseInt(hex.slice(5, 7), 16),
    ];
}

function ColorMarkerRow({marker, index, canRemove}: {marker: ColorMarkerConfig; index: number; canRemove: boolean}) {
    const dispatch = useAppDispatch();
    const update = (updates: Partial<ColorMarkerConfig>) =>
        dispatch(mocapColorMarkerUpdated({index, updates}));
    return <SettingRow label={`Colour ${index + 1}`} info={COLOR_MARKER_INFO}
        control={<div style={{display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap'}}>
            <input aria-label={`Colour ${index + 1} swatch`} type="color"
                value={toHex(marker.targetColorRgb)}
                onChange={event => update({targetColorRgb: fromHex(event.target.value)})}
                style={{width: 44, height: 30, padding: 0, border: 'none', background: 'none'}}/>
            <input aria-label={`Colour ${index + 1} name`} className="setting-text-input"
                value={marker.name} onChange={event => update({name: event.target.value})}
                style={{width: 120}}/>
            <SettingToggleSwitch label={`Enable colour ${index + 1}`} isToggled={marker.enabled}
                onToggle={enabled => update({enabled})}/>
            <ButtonSm text="Remove" className="setting-action-button" textColor="text-white"
                disabled={!canRemove} onClick={() => dispatch(mocapColorMarkerRemoved(index))}/>
        </div>}/>;
}

export default function ColorMarkerSettings() {
    const dispatch = useAppDispatch();
    const config = useAppSelector(state => state.mocap.config);
    return <>
        <SettingsGroupHeading text="Colour tracking" info={COLOR_GROUP_INFO}/>
        <SettingRow label="Detect colour markers" info={COLOR_TOGGLE_INFO} promoted
            control={<SettingToggleSwitch label="Detect colour markers"
                isToggled={config.colorTrackingEnabled}
                onToggle={enabled => dispatch(mocapColorTrackingChanged(enabled))}/>}/>
        {config.colorTrackingEnabled && <>
            {config.colorMarkers.map((marker, index) =>
                <ColorMarkerRow key={index} marker={marker} index={index}
                    canRemove={config.colorMarkers.length > 1}/>)}
            <SettingRow label="Add another colour" info={COLOR_MARKER_INFO}
                control={<ButtonSm text="Add colour" className="setting-action-button"
                    textColor="text-white" onClick={() => dispatch(mocapColorMarkerAdded())}/>}/>
        </>}
    </>;
}
